// SPDX-License-Identifier: Apache-2.0
#include "VolumeGeometry.slangh"
struct Push
{
    uint n,tets,m,collisionTets,entries;
    uint stage,row,slots;
    uint begin,count,mode;
    float dt;
    float4 originDistance,rotation;
    float friction,bias,rest;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> data;
[[vk::binding(1,0)]] StructuredBuffer<uint4> state;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> work;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> contacts;
#include "VolumeMapping.slangh"

float4 delta(uint i) { return asfloat(work[1+i]); }
float3 displacement(uint4 ids,float4 weights)
{
    return combine(delta(ids.x),delta(ids.y),delta(ids.z),delta(ids.w),weights).xyz;
}
float friction(float a,float b)
{
    if(p.mode==1) return min(a,b);
    if(p.mode==2) return a*b;
    if(p.mode==3) return max(a,b);
    return .5f*(a+b);
}
void plane(uint i)
{
    uint face=p.begin+i/4;
    uint index=data[5*p.tets+2*p.collisionTets+p.entries+4*face+(i%4)];
    if(index>=p.m) { fail(0x800000); return; }
    float3 x=asfloat(state[2*p.n+index].xyz);
    float3 r=x-p.originDistance.xyz;
    float4 q=p.rotation;
    // Match the contraction order of inverse rotation before subtracting
    // rest separation. A one-ulp distance change can change contact activity.
    precise float3 v=r*2.f;
    precise float w2=fma(q.w,q.w,-.5f);
    precise float first=fma(v.x,w2,-wedge(q.xyz,v).x*q.w);
    precise float dist=fma(q.x,inner(q.xyz,v),first);
    if(!isfinite(dist)) { fail(0x800000); return; }
    if(dist>p.originDistance.w) return;
    uint ticket;
    InterlockedAdd(contacts[0].x,1,ticket);
    if(ticket>=p.slots) { fail(0x1000000); return; }
    uint at=1+4*ticket;
    contacts[at]=0;
    uint t;
    float4 w;
    if(!mapPoint(face,x,t,w)) { fail(0x800000); return; }
    float3 normal=-float3(fma(q.x,2*q.x,fma(q.w,2*q.w,-1.f)),fma(q.z,2*q.w,2*q.y*q.x),fma(-q.y,2*q.w,2*q.z*q.x));
    float pen=(dist-p.rest)+inner(displacement(tet(t),w),normal);
    float mu=friction(p.friction,asfloat(data[4*p.tets+t]));
    if(!isfinite(mu) || !isfinite(pen)) { fail(0x800000); return; }
    contacts[at]=uint4(t,0,asuint(mu),asuint(p.bias));
    contacts[at+1]=asuint(w);
    contacts[at+2]=asuint(float4(normal,pen));
    contacts[at+3]=0;
}

void solve(uint at)
{
    uint4 item=contacts[at];
    uint4 ids=tet(item.x);
    float4 w=asfloat(contacts[at+1]);
    float4 n=asfloat(contacts[at+2]);
    float3 rel=-displacement(ids,w);
    float invDt=1.f/p.dt;
    float cn=max(asfloat(item.w),(n.w+inner(rel,n.xyz))*invDt);
    if(!isfinite(cn)) { fail(0x2000000); return; }
    if(p.stage==1)
    {
        // Active contacts remain active for the rest of this step.
        if(item.y==0 && cn>=0) return;
        contacts[at].y=1;
        for(uint j=0;j<4;++j)
            if(w[j]>1.e-3f && delta(ids[j]).w!=0) scatter(ids[j],3,1.f);
        return;
    }
    if(item.y==0) return;
    float4 masses;
    for(uint k=0;k<4;++k)
    {
        uint refs;
        InterlockedOr(work[1+p.n+ids[k]].w,0,refs);
        masses[k]=delta(ids[k]).w*asfloat(refs);
    }
    float4 w2=w*w;
    float unit=fma(w2.w,masses.w,inner(w2.xyz,masses.xyz));
    float mult=unit>0?1.f/unit:0;
    float old=asfloat(contacts[at+3].x);
    float dn=max(-cn*mult,-old);
    float3 right=float3(1,0,0);
    if(abs(n.y)<=.9999f)
    {
        right=float3(n.z,0,-n.x);
        right*=inverseLength(sqrt(sq(right)));
    }
    float3 up=wedge(n.xyz,right);
    float2 ct=float2(inner(right,rel),inner(up,rel))*invDt;
    precise float3 tangentVel=fma(right,ct.xxx,up*ct.y);
    float len2=sq(tangentVel);
    float3 tangent=0;
    float df=0;
    if(len2>1.e-14f)
    {
        // FEM rigid friction uses reciprocal square root directly. Rounding
        // sqrt first changes the tangential impulse during sustained contact.
        tangent=tangentVel*rsqrt(len2);
        float2 lt=ct*mult;
        df=-min(sqrt(fma(lt.x,lt.x,lt.y*lt.y)),asfloat(item.z)*abs(dn));
    }
    precise float3 shift=-fma(n.xyz,dn.xxx,tangent*df)*p.dt;
    if(!isfinite(old+dn) || !isfinite(unit) || !all(isfinite(shift))) { fail(0x2000000); return; }
    contacts[at+3].x=asuint(old+dn);
    for(uint i=0;i<4;++i)
    {
        if(masses[i]<=0) continue;
        float3 dx=shift*(masses[i]*w[i]);
        for(uint j=0;j<3;++j) scatter(ids[i],j,dx[j]);
    }
}

[numthreads(128,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    uint i=index.x+index.y*p.row;
    if(p.stage==0)
    {
        if(i<p.count) plane(i);
    }
    else if(i<p.slots && i<contacts[0].x) solve(1+4*i);
}
