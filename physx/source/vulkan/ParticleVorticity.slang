// SPDX-License-Identifier: Apache-2.0
// One invocation owns one complete ordered neighborhood traversal. Keep
// curls separate from impulses until every particle's curl is available.
struct Push
{
    uint n,groups,materials,stride,limit,row,stage,tmp;
    float radius,invRadius,spiky2,scale;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> grid;
[[vk::binding(1,0)]] StructuredBuffer<uint> metadata;
[[vk::binding(2,0)]] StructuredBuffer<uint> contacts;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> work;

float norm2(float3 v)
{
    return fma(v.z,v.z,fma(v.x,v.x,v.y*v.y));
}
float3 cross3(float3 a,float3 b)
{
    precise float3 neg=a.zxy*b.yzx;
    return fma(a.yzx,b.zxy,-neg);
}
float3 position(uint index)
{
    uint a=4*index;
    return asfloat(uint3(grid[a],grid[a+1],grid[a+2]));
}
void save(uint a,float4 v)
{
    uint4 u=asuint(v);
    work[a]=u.x; work[a+1]=u.y; work[a+2]=u.z; work[a+3]=u.w;
}
void reject(uint index,uint error)
{
    uint old;
    InterlockedOr(work[index],error,old);
}
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint n=p.n,i=id.x+p.row*id.y;
    uint live=metadata[0],span=p.limit*n;
    if(p.stage==0)
    {
        if(work[0]!=0 || live>n)
        {
            if(i==0) reject(2,work[0]!=0?work[0]:65536);
            return;
        }
    }
    else if(work[2]!=0)
    {
        if(i==0) reject(0,work[2]);
        return;
    }
    if(i>=live) return;
    uint err=p.stage==0?2:0;
    uint phase=grid[16*n+i],group=phase&0xfffffu;
    if(group>=p.groups) { reject(err,131072); return; }
    uint mi=metadata[1+n+group];
    if(mi>=p.materials) { reject(err,131072); return; }
    float strength=asfloat(metadata[1+n+p.groups+mi*p.stride+7]);
    if(!isfinite(strength) || strength<0.0f) { reject(err,67108864); return; }
    uint outBase=p.tmp+4*(p.stage*n+i);
    if((phase&0x400000u)==0 || strength==0.0f) { save(outBase,0.0f); return; }
    uint count=contacts[3*span+i];
    if(count>p.limit) { reject(err,524288); return; }
    float3 xi=position(i),vi=position(n+i);
    float3 sum=0.0f;
    float weight=0.0f;
    uint previous=0;
    for(uint k=0;k<count;++k)
    {
        uint j=contacts[2*span+k*live+i];
        if(j>=live || j==i) { reject(err,2097152); return; }
        // PhysX 5.9.1 ps_vorticityConfinementLaunch prefetches the
        // next position before advancing its velocity index.
        uint velocityIndex=k==0?j:previous;
        previous=j;
        uint other=grid[16*n+j];
        if(p.stage==0?(other&0x400000u)==0:phase!=other) continue;
        float3 diff=xi-position(j);
        float d2=norm2(diff);
        if(!isfinite(d2)) { reject(err,134217728); return; }
        if(d2>p.radius*p.radius || d2<=0.0f) continue;
        precise float3 normal=diff*rsqrt(d2);
        float slope=-p.spiky2*fma(-sqrt(d2),p.invRadius,1.0f);
        precise float3 grad=normal*slope;
        if(p.stage==0)
            sum+=cross3(position(n+velocityIndex)-vi,grad);
        else
        {
            sum=fma(grad,asfloat(work[p.tmp+4*j+3]).xxx,sum);
            weight+=1.0f;
        }
    }
    float magnitude2=norm2(sum);
    if(!isfinite(magnitude2)) { reject(err,134217728); return; }
    if(p.stage==0) save(outBase,float4(sum,sqrt(magnitude2)));
    else
    {
        uint a=p.tmp+4*i;
        float3 curl=asfloat(uint3(work[a],work[a+1],work[a+2]));
        precise float3 dir=magnitude2>0.0f?sum*rsqrt(magnitude2):float3(0.0f);
        float3 impulse=fma(cross3(dir,curl),(p.scale*strength).xxx,float3(0.0f));
        if(!all(isfinite(impulse))) { reject(0,268435456); return; }
        // CUDA accumulates the scaled cross product into +0. Some SPIR-V
        // compilers fold fma(x,y,0) into a multiply, retaining -0 instead.
        for(uint axis=0;axis<3;++axis)
            if(asuint(impulse[axis])==0x80000000u) impulse[axis]=0.0f;
        save(outBase,float4(impulse,weight));
    }
}
