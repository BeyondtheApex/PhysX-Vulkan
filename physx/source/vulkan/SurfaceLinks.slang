// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// FEMClothExternalSolve.cu, cloth_solveOutputAttachmentClothClothDeltaVLaunch
struct Push { uint n,count,row,stage; float dt; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> state;
[[vk::binding(1,0)]] StructuredBuffer<uint4> links;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> delta;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
void fail(uint bit) { InterlockedOr(status[0],bit); }
void accumulate(uint i,uint j,float v)
{
    uint old;
    InterlockedOr(delta[i][j],0,old);
    for(;;)
    {
        precise float next=asfloat(old)+v;
        if(!isfinite(next)) { fail(512); return; }
        uint seen;
        InterlockedCompareExchange(delta[i][j],old,asuint(next),seen);
        if(old==seen) break;
        old=seen;
    }
}

float3 point(float3 x,float3 y,float3 z,float3 weights)
{
    // The y term is rounded before x enters the fused multiply-add.
    return fma(z,weights.z.xxx,fma(x,weights.x.xxx,y*weights.y));
}
float mass(float3 a,float3 b)
{
    return fma(a.z,b.z,fma(a.y,b.y,a.x*b.x));
}
void project(uint i)
{
    uint3 a=links[4*i].xyz,b=links[4*i+2].xyz;
    if(any(a>=p.n) || any(b>=p.n)) { fail(2048); return; }
    float3 u=asfloat(links[4*i+1].xyz),v=asfloat(links[4*i+3].xyz);
    float4 x=state[a.x],y=state[a.y],z=state[a.z];
    float4 r=state[b.x],s=state[b.y],t=state[b.z];
    precise float3 wa=u*float3(x.w,y.w,z.w),wb=v*float3(r.w,s.w,t.w);
    precise float den=mass(wa,u)+mass(wb,v);
    if(!isfinite(den)) { fail(2048); return; }
    if(den<=0) return;
    precise float3 error=point(r.xyz,s.xyz,t.xyz,v)-point(x.xyz,y.xyz,z.xyz,u);
    precise float3 dx=error*(1.f/den);
    if(!all(isfinite(dx))) { fail(2048); return; }
    [unroll] for(uint k=0;k<3;++k)
    {
        if(wa[k]>0)
        {
            for(uint j=0;j<3;++j) accumulate(a[k],j,dx[j]*wa[k]);
            accumulate(a[k],3,1.f);
        }
        if(wb[k]>0)
        {
            for(uint j=0;j<3;++j) accumulate(b[k],j,-dx[j]*wb[k]);
            accumulate(b[k],3,1.f);
        }
    }
}
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+p.row*id.y;
    if(p.stage==0)
    {
        if(i<p.count) project(i);
        return;
    }
    if(i>=p.n) return;
    // The volume projection stores its error word and a reserved vertex
    // range before the external deltas. Propagate that error to the pool.
    if(p.stage==2 && i==0)
    {
        if(delta[0].x!=0) fail(delta[0].x);
    }
    uint at=p.stage==2?1+p.n+i:i;
    float4 value=asfloat(delta[at]);
    if(value.w!=0)
    {
        float3 dx=value.xyz*(1.f/value.w);
        float3 pos=state[i].xyz+dx;
        float3 vel=fma(dx,(1.f/p.dt).xxx,state[p.n+i].xyz);
        float3 accumulated=state[2*p.n+i].xyz+dx;
        if(!all(isfinite(pos)) || !all(isfinite(vel)) || !all(isfinite(accumulated))) { fail(512); return; }
        state[i].xyz=pos;
        state[p.n+i].xyz=vel;
        state[2*p.n+i].xyz=accumulated;
    }
    delta[at]=0;
}
