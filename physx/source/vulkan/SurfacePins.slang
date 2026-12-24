// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// FEMClothExternalSolve.cu, cloth_rigidAttachmentPrepareLaunch and attachments.cuh
#include "VolumeGeometry.slangh"
struct Push
{
    uint n,count,row,stage;
    float dt,bias;
    uint tgs,refs;
    uint first,planes,slots;
    float pen;
};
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
    uint base=p.first+4*i;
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
float friction(float a,float b,uint mode)
{
    if(mode==1) return min(a,b);
    if(mode==2) return a*b;
    if(mode==3) return max(a,b);
    return .5f*(a+b);
}
float3 tangentAxis(float3 n)
{
    float3 right=float3(1,0,0);
    if(abs(n.y)<=.9999f)
    {
        right=float3(n.z,0,-n.x);
        right*=inverseLength(sqrt(sq(right)));
    }
    return right;
}
uint planeBase() { return p.first+4*p.count; }
uint slotBase() { return planeBase()+3*p.planes; }
// Each plane tests the current predicted position of every vertex.
// Compact contacts before the indirect count and solve dispatches.
void generate(uint i)
{
    uint j=i%p.n,k=i/p.n;
    if(k>=p.planes) return;
    uint at=planeBase()+3*k;
    float4 origin=asfloat(pins[at]),q=asfloat(pins[at+1]);
    float4 mat=asfloat(pins[at+2]);
    precise float3 v=(state[j].xyz-origin.xyz)*2.f;
    precise float w2=fma(q.w,q.w,-.5f);
    precise float first=fma(v.x,w2,-wedge(q.xyz,v).x*q.w);
    precise float dist=fma(q.x,inner(q.xyz,v),first);
    if(!isfinite(dist)) { fail(8192); return; }
    if(dist>origin.w) return;
    float3 normal=-float3(fma(q.x,2*q.x,fma(q.w,2*q.w,-1.f)),fma(q.z,2*q.w,2*q.y*q.x),fma(-q.y,2*q.w,2*q.z*q.x));
    float mu=friction(mat.x,asfloat(pins[1+j/4][j%4]),asuint(mat.y));
    float pen=(dist-mat.z)+inner(state[2*p.n+j].xyz,normal);
    if(!isfinite(pen) || !isfinite(mu)) { fail(8192); return; }
    uint ticket;
    InterlockedAdd(pins[0].x,1,ticket);
    if(ticket>=p.slots) { fail(0x4000u); return; }
    uint outAt=slotBase()+ticket*2;
    pins[outAt]=uint4(j,0,asuint(mu),0);
    pins[outAt+1]=asuint(float4(normal,pen));
}
void solve(uint i)
{
    if(i>=p.slots || i>=pins[0].x) return;
    uint at=slotBase()+2*i;
    uint4 item=pins[at];
    if(item.x>=p.n) { fail(8192); return; }
    float4 n=asfloat(pins[at+1]);
    float4 dx=state[2*p.n+item.x];
    float3 rel=-dx.xyz;
    float invDt=1.f/p.dt;
    float cn=max(p.pen,(n.w+inner(rel,n.xyz))*invDt);
    if(!isfinite(cn)) { fail(8192); return; }
    if(p.stage==6)
    {
        if(item.y==0 && cn>=0) return;
        pins[at].y=1;
        if(dx.w!=0) accumulate(item.x,3,1.f);
        return;
    }
    if(item.y==0 || dx.w==0) return;
    float unit=dx.w*asfloat(delta[item.x].w);
    float mult=unit>0?1.f/unit:0;
    float old=asfloat(item.w);
    float dn=max(-cn*mult,-old);
    float3 right=tangentAxis(n.xyz),up=wedge(n.xyz,right);
    float2 ct=float2(inner(right,rel),inner(up,rel))*invDt;
    precise float3 tangentVel=fma(right,ct.xxx,up*ct.y);
    float len2=sq(tangentVel);
    float3 tangent=0;
    float df=0;
    if(len2>1.e-14f)
    {
        tangent=tangentVel*rsqrt(len2);
        float2 lt=ct*mult;
        df=-min(sqrt(fma(lt.x,lt.x,lt.y*lt.y)),asfloat(item.z)*abs(dn));
    }
    precise float3 shift=-fma(n.xyz,dn.xxx,tangent*df)*p.dt;
    if(!isfinite(old+dn) || !isfinite(unit) || !all(isfinite(shift))) { fail(8192); return; }
    pins[at].w=asuint(old+dn);
    for(uint j=0;j<3;++j) accumulate(item.x,j,shift[j]*unit);
}
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+p.row*id.y;
    if(i<id.x) return;
    if(p.stage==4) { generate(i); return; }
    if(p.stage==5)
    {
        if(i==0)
        {
            uint groups=(min(pins[0].x,p.slots)+127)/128;
            pins[0].yzw=uint3(min(groups,65535u),(groups+65534)/65535,1);
        }
        return;
    }
    if(p.stage>=6) { solve(i); return; }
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
