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

void fail(uint reason) { InterlockedOr(work[0].x,reason); }
uint4 tet(uint i)
{
    return uint4(data[4*i],data[4*i+1],data[4*i+2],data[4*i+3]);
}
float4 weights(float3 x,float3 a,float3 ab,float3 ac,float3 ad,float det)
{
    float3 v=x-a;
    float y=inner(v,wedge(ac,ad))/det;
    float z=inner(ab,wedge(v,ad))/det;
    float w=inner(ab,wedge(ac,v))/det;
    precise float u=1.f-y;
    u-=z;
    u-=w;
    return float4(u,y,z,w);
}
void closest(float3 x,float3 a,float3 b,float3 c,inout float dist,inout float3 point)
{
    float3 q=nearest(x,a,b,c);
    float d=sq(x-q);
    if(d<dist) { point=q; dist=d; }
}
bool mapPoint(uint id,float3 x,out uint index,out float4 bary)
{
    index=0;
    bary=0;
    if(id>=p.collisionTets || !all(isfinite(x))) return false;
    uint ends=5*p.tets;
    if(p.slots!=0)
    {
        index=data[ends+p.collisionTets+p.entries+id];
        if(index>=p.tets) return false;
    }
    uint begin=id==0?0:data[ends+id-1];
    uint end=data[ends+id];
    if(end>p.entries || begin>end) return false;
    float limit=3.402823466e38f;
    uint lane=32;
    for(uint j=begin;j<end;++j)
    {
        uint t=data[ends+p.collisionTets+j];
        if(t>=p.tets) return false;
        uint4 ids=tet(t);
        if(any(ids>=p.n)) return false;
        float3 a=asfloat(state[ids.x].xyz),b=asfloat(state[ids.y].xyz);
        float3 c=asfloat(state[ids.z].xyz),d=asfloat(state[ids.w].xyz);
        float3 ab=b-a,ac=c-a,ad=d-a;
        float det=inner(ab,wedge(ac,ad));
        if(!isfinite(det)) return false;
        if(det<=1.e-9f) continue;
        float4 w=weights(x,a,ab,ac,ad,det);
        if(all(w>=-1.e-5f) && all(w<=1.f+1.e-5f))
        {
            index=t;
            bary=saturate(w);
            return true;
        }
        float3 q=0;
        float dist=3.402823466e38f;
        closest(x,a,b,c,dist,q);
        closest(x,a,c,d,dist,q);
        closest(x,a,d,b,dist,q);
        closest(x,b,d,c,dist,q);
        uint local=(j-begin)%32;
        if(dist<limit || (dist==limit && local<lane))
        {
            limit=dist;
            index=t;
            lane=local;
            bary=saturate(weights(q,a,ab,ac,ad,det));
        }
    }
    // The upstream mapping uses zero weights on tet zero when every
    // candidate is inverted or degenerate.
    return all(isfinite(bary));
}
float4 combine(float4 a,float4 b,float4 c,float4 d,float4 w)
{
    precise float4 v=b*w.y;
    v=fma(a,w.xxxx,v);
    v=fma(c,w.zzzz,v);
    return fma(d,w.wwww,v);
}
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

void scatter(uint id,uint k,float delta)
{
    uint at=1+p.n+id;
    uint old;
    InterlockedOr(work[at][k],0,old);
    for(;;)
    {
        float sum=asfloat(old)+delta;
        if(!isfinite(sum)) { fail(0x400000); return; }
        uint prev;
        InterlockedCompareExchange(work[at][k],old,asuint(sum),prev);
        if(old==prev) break;
        old=prev;
    }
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
