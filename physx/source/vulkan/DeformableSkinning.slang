// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// gpucommon/src/CUDA/utility.cu. Four bindings keep the Vulkan 1.2 minimum.
// When views share buffers, resolve indices and consume attributes in one
// invocation. Independent buffers keep the four-binding gather path.
struct Push
{
    uint vertex,normal,element,embedding,outputBase;
    uint vertexStep,normalStep,outputStep;
    uint vertices,elements,volume;
    float thickness;
    uint stage,first,count,step;
};
struct Packet { uint4 words[8]; };
[[vk::push_constant]] ConstantBuffer<Packet> packet;
uint readWord(uint k) { return packet.words[k>>2][k&3]; }
Push decodePush(uint row)
{
    Push p;
    uint4 a=packet.words[0];
    if((a.x&0x80000000u)==0)
    {
        uint4 b=packet.words[1],c=packet.words[2],d=packet.words[3];
        p.vertex=a.x; p.normal=a.y; p.element=a.z; p.embedding=a.w;
        p.outputBase=b.x; p.vertexStep=b.y; p.normalStep=b.z; p.outputStep=b.w;
        p.vertices=c.x; p.elements=c.y; p.volume=c.z; p.thickness=asfloat(c.w);
        p.stage=d.x; p.first=d.y; p.count=d.z; p.step=d.w;
    }
    else
    {
        uint k=2+10*row;
        p.vertex=readWord(k); p.normal=readWord(k+1); p.element=readWord(k+2);
        p.embedding=readWord(k+3); p.outputBase=readWord(k+4);
        uint strides=readWord(k+5);
        p.vertexStep=strides&1023; p.normalStep=(strides>>10)&1023; p.outputStep=strides>>20;
        p.vertices=readWord(k+6); p.elements=readWord(k+7); p.volume=(a.x>>8)&1;
        p.thickness=asfloat(readWord(k+9));
        p.stage=a.x&255; p.first=0; p.step=a.y;
        p.count=p.stage==5?readWord(k+8):(p.stage==1?p.elements:p.vertices);
    }
    return p;
}
[[vk::binding(0,0)]] StructuredBuffer<uint> source;
[[vk::binding(1,0)]] StructuredBuffer<uint> aux;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> result;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> tile;

void fail(uint code) { InterlockedOr(tile[0],code); }

float3 position(Push p,uint id)
{
    uint k=p.vertex+id*p.vertexStep;
    return asfloat(uint3(source[k],source[k+1],source[k+2]));
}
float3 normalAt(Push p,uint id)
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
void accumulate(Push p,uint i)
{
    uint at=p.element+3*i;
    uint3 ids=uint3(aux[at],aux[at+1],aux[at+2]);
    if(any(ids>=p.vertices)) { fail(2); return; }
    float3 a=position(p,ids.x),ab=position(p,ids.y)-a,ac=position(p,ids.z)-a;
    precise float3 n=fma(ab.yzx,ac.zxy,-ab.zxy*ac.yzx);
    [unroll] for(uint j=0;j<3;++j)
    {
        uint k=p.normal+ids[j]*p.normalStep;
        [unroll] for(uint d=0;d<3;++d) addComponent(k+d,n[d]);
    }
}
bool fetchGuide(Push p,uint i,out uint4 ids,out uint3 data)
{
    ids=0;
    data=0;
    uint k=p.embedding+4*(p.first+i);
    uint id=aux[k+3];
    if(id>=p.elements) { fail(1); return false; }
    uint base=p.element+(3+p.volume)*id;
    ids=uint4(source[base],source[base+1],source[base+2],0);
    if(p.volume!=0) ids.w=source[base+3];
    if(any(ids>=p.vertices)) { fail(2); return false; }
    data=uint3(aux[k],aux[k+1],aux[k+2]);
    return true;
}
void gather(Push p,uint i)
{
    uint t=1+7*i;
    uint4 ids;
    uint3 data;
    if(!fetchGuide(p,i,ids,data)) { tile[t]=0xffffffffu; return; }
    [unroll] for(uint j=0;j<4;++j) tile[t+j]=ids[j];
    [unroll] for(uint j=0;j<3;++j) tile[t+4+j]=data[j];
}
float3 weighted(float3 a,float3 b,float3 c,float3 w)
{
    return fma(c,w.zzz,fma(a,w.xxx,b*w.y));
}
float3 tangentProjection(float3 q,float3 a,float3 n)
{
    return fma(-n,inner(q-a,n).xxx,q);
}
void evaluate(Push p,uint i)
{
    uint4 ids;
    uint3 raw;
    if(p.stage==5)
    {
        if(!fetchGuide(p,i,ids,raw)) return;
    }
    else
    {
        uint t=1+7*i;
        if(tile[t]==0xffffffffu) return;
        ids=uint4(tile[t],tile[t+1],tile[t+2],tile[t+3]);
        raw=uint3(tile[t+4],tile[t+5],tile[t+6]);
    }
    float3 a=position(p,ids.x),b=position(p,ids.y),c=position(p,ids.z);
    float3 data=asfloat(raw);
    uint k=p.outputBase+(p.first+i)*p.outputStep;
    if(p.volume!=0)
    {
        precise float s=1.f-data.x-data.y-data.z;
        put(k,fma(position(p,ids.w),s.xxx,weighted(a,b,c,data)));
        return;
    }
    precise float3 uvw=float3(data.xy,1.f-data.x-data.y);
    precise float3 w=max(uvw,float3(0));
    float sum=w.x+w.y+w.z;
    if(sum>0) w*=1.f/sum;
    float3 na=normalAt(p,ids.x),nb=normalAt(p,ids.y),nc=normalAt(p,ids.z);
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
    Push p=decodePush(tid.y);
    [loop] for(uint i=tid.x;i<p.count;i+=p.step)
    {
        if(p.stage==0) put(p.normal+i*p.normalStep,float3(0));
        else if(p.stage==1) accumulate(p,i);
        else if(p.stage==2)
        {
            uint k=p.normal+i*p.normalStep;
            float3 n=asfloat(uint3(result[k],result[k+1],result[k+2]));
            safeUnit(n);
            put(k,n);
        }
        else if(p.stage==3) gather(p,i);
        else evaluate(p,i);
    }
}
