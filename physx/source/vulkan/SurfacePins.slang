// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// FEMClothExternalSolve.cu, cloth_rigidAttachmentPrepareLaunch and attachments.cuh
struct Push { uint n,count,row,stage; float dt,bias; uint tgs,refs; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> state;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> pins;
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
    return fma(z,weights.z.xxx,fma(x,weights.x.xxx,y*weights.y));
}
float mass(float3 a,float3 b)
{
    return fma(a.z,b.z,fma(a.y,b.y,a.x*b.x));
}
void pin(uint i)
{
    uint base=4*i;
    uint3 ids=pins[base].xyz;
    if(any(ids>=p.n)) { fail(4096); return; }
    float3 w=asfloat(pins[base+1].xyz);
    uint at=p.stage==0?0:(p.tgs!=0?2*p.n:p.n);
    float4 a=state[at+ids.x],b=state[at+ids.y],c=state[at+ids.z];
    float3 inv=float3(a.w,b.w,c.w);
    if(p.stage==1)
    {
        [unroll] for(uint j=0;j<3;++j)
            if(w[j]>1.e-3f && inv[j]!=0) accumulate(ids[j],3,1.f);
        return;
    }
    precise float3 x=point(a.xyz,b.xyz,c.xyz,w);
    precise float3 q=w*w;
    float m=mass(q,inv);
    if(p.stage==0)
    {
        float3 target=asfloat(pins[base+2].xyz);
        pins[base+3]=asuint(float4(target-x,m>0?1.f/m:0));
        return;
    }
    float4 data=asfloat(pins[base+3]);
    float3 split=inv*asfloat(uint3(delta[ids.x].w,delta[ids.y].w,delta[ids.z].w));
    float weighted=mass(q,split);
    if(data.w==0 || weighted==0) return;
    float refs=float(p.refs);
    precise float den=refs/data.w-fma(refs,m,-weighted);
    float rate=1.f/p.dt;
    precise float3 error=p.tgs!=0?fma(-data.xyz,p.bias.xxx,x)*rate:fma(-data.xyz*p.bias,rate.xxx,x);
    precise float3 shift=-p.dt*(error*(1.f/den));
    if(!all(isfinite(shift))) { fail(4096); return; }
    [unroll] for(uint j=0;j<3;++j)
    {
        float factor=split[j]*w[j];
        if(factor>0)
            for(uint k=0;k<3;++k) accumulate(ids[j],k,shift[k]*factor);
    }
}
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+p.row*id.y;
    if(p.stage<3)
    {
        if(i<p.count) pin(i);
        return;
    }
    if(i>=p.n) return;
    float4 value=asfloat(delta[i]);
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
    delta[i]=0;
}
