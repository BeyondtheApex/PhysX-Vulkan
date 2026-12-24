// SPDX-License-Identifier: Apache-2.0
#include "VolumeGeometry.slangh"
struct Push
{
    uint n,tets,m,collisionTets,entries;
    uint stage,row,tgs,first;
    float rest,dt,bias;
    uint slots;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> data;
[[vk::binding(1,0)]] StructuredBuffer<uint4> state;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> work;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> contacts;

#include "VolumeMapping.slangh"
float response(uint t,float4 w)
{
    uint4 ids=tet(t);
    float mass=combine(asfloat(state[ids.x]),asfloat(state[ids.y]),asfloat(state[ids.z]),asfloat(state[ids.w]),w).w;
    return mass*sqrt(fma(w.w,w.w,sq(w.xyz)));
}
void prepare(uint v,uint raw,uint dst)
{
    contacts[dst]=uint4(0xffffffffu);
    uint4 pair=contacts[raw];
    uint a,b;
    float4 w0,w1;
    if(!mapPoint(pair.x,asfloat(state[2*p.n+v].xyz),a,w0) ||
       !mapPoint(pair.y,asfloat(contacts[raw+1].xyz),b,w1))
    { fail(0x200000); return; }
    float mult=1.f/max(1.e-16f,response(a,w0)+response(b,w1));
    float friction=.5f*(asfloat(data[4*p.tets+a])+asfloat(data[4*p.tets+b]));
    if(!isfinite(mult) || !isfinite(friction) || friction<0) { fail(0x200000); return; }
    contacts[dst]=uint4(a,b,asuint(mult),asuint(friction));
    contacts[dst+1]=asuint(w0);
    contacts[dst+2]=asuint(w1);
    contacts[dst+3]=0;
}

float4 motion(uint i)
{
    if(p.tgs!=0) return asfloat(work[1+i]);
    return asfloat(state[p.n+i]);
}
float3 interpolate(uint4 ids,float4 w)
{
    return combine(motion(ids.x),motion(ids.y),motion(ids.z),motion(ids.w),w).xyz;
}
void contribute(uint4 ids,float4 w,float3 shift)
{
    for(uint j=0;j<4;++j)
    {
        float inv=motion(ids[j]).w;
        if(inv>0 && abs(w[j])>1.e-6f)
        {
            float4 d=float4(shift*(inv*w[j]),1);
            [unroll] for(uint k=0;k<4;++k) scatter(ids[j],k,d[k]);
        }
    }
}
void solve(uint raw,uint dst)
{
    uint4 pair=contacts[dst];
    if(any(pair.xy>=p.tets)) { fail(0x400000); return; }
    uint4 a=tet(pair.x),b=tet(pair.y);
    if(any(a>=p.n) || any(b>=p.n)) { fail(0x400000); return; }
    float4 wa=asfloat(contacts[dst+1]),wb=asfloat(contacts[dst+2]);
    float3 rel=interpolate(b,wb)-interpolate(a,wa);
    float4 pen=asfloat(contacts[raw+2]);
    float3 normal=-pen.xyz;
    float sep=pen.w-(p.slots==0?2.f*p.rest:asfloat(contacts[raw+1].w));
    float speed=inner(rel,normal);
    float3 tanDir=fma(-speed.xxx,normal,rel);
    float linear=sqrt(sq(tanDir));
    if(linear>0) tanDir*=inverseLength(linear);
    float projected=speed;
    if(p.tgs==0)
    {
        float3 pa=combine(asfloat(state[a.x]),asfloat(state[a.y]),asfloat(state[a.z]),asfloat(state[a.w]),wa).xyz;
        float3 pb=combine(asfloat(state[b.x]),asfloat(state[b.y]),asfloat(state[b.z]),asfloat(state[b.w]),wb).xyz;
        projected=inner(pb-pa,normal);
    }
    float err=projected+sep;
    float2 old=0;
    if(p.first==0) old=asfloat(contacts[dst+3].xy);
    float mult=asfloat(pair.z);
    float dn=max(-old.x,(p.tgs!=0?-err:fma(-err,p.bias,-speed))*mult);
    float cap=(old.x+dn)*asfloat(pair.w);
    float df=min(fma(linear,mult,old.y),cap)-old.y;
    float2 accumulated=old+float2(dn,df);
    if(!all(isfinite(accumulated)) || !isfinite(err)) { fail(0x400000); return; }
    if(dn!=0 || df!=0)
    {
        // Round the normal contribution first. Fusing the opposite
        // product changes the next iteration's tangential displacement.
        precise float3 shift=fma(tanDir,df.xxx,-normal*dn);
        if(p.tgs!=0) shift*=p.bias;
        shift*=p.dt;
        contribute(a,wa,shift);
        contribute(b,wb,-shift);
    }
    contacts[dst+3]=uint4(asuint(accumulated),0,0);
}
[numthreads(128,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    uint v=index.x+index.y*p.row;
    uint slots=p.slots==0?p.m:p.slots;
    if(v>=slots) return;
    uint raw=1+3*v;
    if(contacts[0].x!=0) { fail(0x200000); return; }
    if(p.slots!=0 && v>=contacts[0].y) return;
    if(contacts[raw].x==0xffffffffu) return;
    uint dst=1+3*slots+4*v;
    uint vertex=p.slots==0?v:contacts[raw].z;
    if(vertex>=p.m) { fail(0x200000); return; }
    if(p.stage==0) prepare(vertex,raw,dst);
    else solve(raw,dst);
}
