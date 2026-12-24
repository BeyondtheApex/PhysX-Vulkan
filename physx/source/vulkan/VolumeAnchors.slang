// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Vertex and tetrahedral constraints from softBodyGM.cu and attachments.cuh.
#include "VolumeGeometry.slangh"
struct Push
{
    uint n,count,row,stage;
    uint tgs,references;
    float dt,bias;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> state;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> work;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> pins;
#include "VolumeScatter.slangh"

float4 motion(uint id)
{
    return asfloat(p.tgs!=0?work[1+id]:state[p.n+id]);
}
float response(float4 w,float4 m)
{
    float4 sqw=w*w;
    return fma(sqw.w,m.w,inner(sqw.xyz,m.xyz));
}

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+id.y*p.row;
    if(i>=p.count) return;
    uint at=4*i;
    uint4 ids=pins[at];
    if(any(ids>=p.n)) { fail(0x4000000); return; }
    float4 w=asfloat(pins[at+1]);
    if(p.stage==0)
    {
        float4 a=asfloat(state[ids.x]),b=asfloat(state[ids.y]);
        float4 c=asfloat(state[ids.z]),d=asfloat(state[ids.w]);
        float3 point=combine(a,b,c,d,w).xyz;
        float inv=response(w,float4(a.w,b.w,c.w,d.w));
        float3 error=asfloat(pins[at+2].xyz)-point;
        if(!all(isfinite(error)) || !isfinite(inv)) { fail(0x4000000); return; }
        pins[at+3]=asuint(float4(error,inv>0?1.f/inv:0));
        return;
    }
    if(p.stage==1)
    {
        [unroll] for(uint j=0;j<4;++j)
            if(w[j]>1.e-3f && asfloat(state[p.n+ids[j]].w)!=0) scatter(ids[j],3,1.f);
        return;
    }
    float4 a=motion(ids.x),b=motion(ids.y),c=motion(ids.z),d=motion(ids.w);
    float4 mass=float4(a.w,b.w,c.w,d.w);
    float4 split;
    [unroll] for(uint j=0;j<4;++j)
    {
        uint hits;
        InterlockedOr(work[1+p.n+ids[j]].w,0,hits);
        split[j]=mass[j]*asfloat(hits);
    }
    float4 prepared=asfloat(pins[at+3]);
    float weighted=response(w,split);
    if(prepared.w==0 || weighted==0) return;
    float refs=float(p.references);
    precise float correction=fma(refs,response(w,mass),-weighted);
    precise float divisor=refs/prepared.w-correction;
    float3 movement=combine(a,b,c,d,w).xyz;
    float rate=1.f/p.dt;
    precise float3 velocity=p.tgs!=0?fma(-prepared.xyz,p.bias.xxx,movement)*rate:
                                      fma(-prepared.xyz*p.bias,rate.xxx,movement);
    precise float3 shift=-velocity*(1.f/divisor)*p.dt;
    if(!all(isfinite(shift))) { fail(0x4000000); return; }
    for(uint j=0;j<4;++j)
    {
        if(split[j]<=0 || w[j]==0) continue;
        float3 dx=shift*(split[j]*w[j]);
        for(uint k=0;k<3;++k) scatter(ids[j],k,dx[k]);
    }
}
