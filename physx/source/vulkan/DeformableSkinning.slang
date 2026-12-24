// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// gpucommon/src/CUDA/utility.cu. Four bindings keep the Vulkan 1.2 minimum.
// A gather tile resolves the guide indices before reading strided attributes.
struct Push
{
    uint vertex,normal,element,embedding,outputBase;
    uint vertexStep,normalStep,outputStep;
    uint vertices,elements,volume;
    float thickness;
    uint stage,first,count,step;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> source;
[[vk::binding(1,0)]] StructuredBuffer<uint> aux;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> result;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> tile;

void fail(uint code) { InterlockedOr(tile[0],code); }

float3 position(uint id)
{
    uint k=p.vertex+id*p.vertexStep;
    return asfloat(uint3(source[k],source[k+1],source[k+2]));
}
float3 normalAt(uint id)
{
    uint k=p.normal+id*p.normalStep;
    return asfloat(uint3(aux[k],aux[k+1],aux[k+2]));
}
void put(uint k,float3 value)
{
    if(!all(isfinite(value))) fail(4);
    result[k]=asuint(value.x);
    result[k+1]=asuint(value.y);
    result[k+2]=asuint(value.z);
}
float inner(float3 a,float3 b)
{
    return fma(a.z,b.z,fma(a.x,b.x,a.y*b.y));
}
// Like PxVec3::normalizeSafe, leave sub-epsilon vectors unchanged.
float safeUnit(inout float3 x)
{
    precise float mag=sqrt(inner(x,x));
    if(mag<1.e-20f) return 0;
    x*=1.f/max(mag,1.e-20f);
    return mag;
}
void addComponent(uint at,float value)
{
    uint old;
    InterlockedOr(result[at],0,old);
    for(;;)
    {
        precise float next=asfloat(old)+value;
        if(!isfinite(next)) { fail(4); return; }
        uint seen;
        InterlockedCompareExchange(result[at],old,asuint(next),seen);
        if(seen==old) return;
        old=seen;
    }
}
void accumulate(uint i)
{
    uint at=p.element+3*i;
    uint3 ids=uint3(aux[at],aux[at+1],aux[at+2]);
    if(any(ids>=p.vertices)) { fail(2); return; }
    float3 a=position(ids.x),ab=position(ids.y)-a,ac=position(ids.z)-a;
    precise float3 n=fma(ab.yzx,ac.zxy,-ab.zxy*ac.yzx);
    [unroll] for(uint j=0;j<3;++j)
    {
        uint k=p.normal+ids[j]*p.normalStep;
        [unroll] for(uint d=0;d<3;++d) addComponent(k+d,n[d]);
    }
}
void gather(uint i)
{
    uint k=p.embedding+4*(p.first+i);
    uint id=aux[k+3];
    uint t=1+7*i;
    if(id>=p.elements) { tile[t]=0xffffffffu; fail(1); return; }
    uint base=p.element+(3+p.volume)*id;
    uint4 ids=uint4(source[base],source[base+1],source[base+2],0);
    if(p.volume!=0) ids.w=source[base+3];
    if(any(ids>=p.vertices)) { tile[t]=0xffffffffu; fail(2); return; }
    [unroll] for(uint j=0;j<4;++j) tile[t+j]=ids[j];
    [unroll] for(uint j=0;j<3;++j) tile[t+4+j]=aux[k+j];
}
float3 weighted(float3 a,float3 b,float3 c,float3 w)
{
    return fma(c,w.zzz,fma(a,w.xxx,b*w.y));
}
float3 tangentProjection(float3 q,float3 a,float3 n)
{
    return fma(-n,inner(q-a,n).xxx,q);
}
void evaluate(uint i)
{
    uint t=1+7*i;
    if(tile[t]==0xffffffffu) return;
    uint3 ids=uint3(tile[t],tile[t+1],tile[t+2]);
    float3 a=position(ids.x),b=position(ids.y),c=position(ids.z);
    float3 data=asfloat(uint3(tile[t+4],tile[t+5],tile[t+6]));
    uint k=p.outputBase+(p.first+i)*p.outputStep;
    if(p.volume!=0)
    {
        precise float s=1.f-data.x-data.y-data.z;
        put(k,fma(position(tile[t+3]),s.xxx,weighted(a,b,c,data)));
        return;
    }
    precise float3 uvw=float3(data.xy,1.f-data.x-data.y);
    precise float3 w=max(uvw,float3(0));
    float sum=w.x+w.y+w.z;
    if(sum>0) w*=1.f/sum;
    float3 na=normalAt(ids.x),nb=normalAt(ids.y),nc=normalAt(ids.z);
    float3 n=weighted(na,nb,nc,w);
    safeUnit(n);
    float3 q=weighted(a,b,c,w);
    float3 dir=weighted(tangentProjection(q,a,na),tangentProjection(q,b,nb),tangentProjection(q,c,nc),w)-q;
    float distance=safeUnit(dir)*.625f;
    float offset=p.thickness>0?tanh(distance/p.thickness)*p.thickness:0;
    float3 phong=fma(dir,offset.xxx,q);
    // Keep the extrapolation term for embeddings outside the guide triangle.
    precise float3 point=fma(n,data.zzz,phong)+weighted(a,b,c,uvw)-q;
    put(k,point);
}
[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    [loop] for(uint i=tid.x;i<p.count;i+=p.step)
    {
        if(p.stage==0) put(p.normal+i*p.normalStep,float3(0));
        else if(p.stage==1) accumulate(i);
        else if(p.stage==2)
        {
            uint k=p.normal+i*p.normalStep;
            float3 n=asfloat(uint3(result[k],result[k+1],result[k+2]));
            safeUnit(n);
            put(k,n);
        }
        else if(p.stage==3) gather(i);
        else evaluate(i);
    }
}
