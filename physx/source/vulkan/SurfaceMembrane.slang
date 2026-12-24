// SPDX-License-Identifier: Apache-2.0
#include "VolumeGeometry.slangh"
#include "SurfaceMembrane.slangh"
struct Push { uint n,tris,start,count,row,tgs; float dt; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> state;
[[vk::binding(1,0)]] StructuredBuffer<uint4> model;
[[vk::binding(2,0)]] RWStructuredBuffer<float2> multipliers;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
void fail() { InterlockedOr(status[0],128); }
void storeVertex(uint i,float4 x,float3 old)
{
    float3 correction=x.xyz-old;
    float4 v=state[p.n+i],d=state[2*p.n+i];
    d.xyz+=correction;
    v.xyz=fma(correction,(1.f/p.dt).xxx,v.xyz);
    if(!all(isfinite(x)) || !all(isfinite(v)) || !all(isfinite(d))) { fail(); return; }
    state[i]=x;
    state[p.n+i]=v;
    state[2*p.n+i]=d;
}
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+p.row*id.y;
    if(i>=p.count) return;
    i+=p.start;
    uint3 ids=model[i].xyz;
    if(any(ids>=p.n)) { fail(); return; }
    float4 q=asfloat(model[p.tris+i]);
    float3 m=asfloat(model[2*p.tris+i].xyz);
    if(!all(isfinite(q)) || !all(isfinite(m)) || any(m<0) || m.y>=.5f) { fail(); return; }
    float4 a=state[ids.x],b=state[ids.y],c=state[ids.z];
    float3 x=a.xyz,y=b.xyz,z=c.xyz;
    float2 lambda=0;
    if(p.tgs==0) lambda=multipliers[i];
    membrane(a.xyz,b.xyz,c.xyz,float3(a.w,b.w,c.w),q,m,p.dt,lambda);
    if(!all(isfinite(lambda))) { fail(); return; }
    if(p.tgs==0) multipliers[i]=lambda;
    storeVertex(ids.x,a,x);
    storeVertex(ids.y,b,y);
    storeVertex(ids.z,c,z);
}
