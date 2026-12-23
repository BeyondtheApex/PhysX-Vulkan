// SPDX-License-Identifier: Apache-2.0
// Extended contacts retain their solve order. Read rigid and link poses
// from the same frame used by ArticulationContactPrep.
struct Params
{
    uint bodies,links,patches,points;
    uint indices,indexBase,previousBase,previousCount;
    uint currentBase,forceCount,reportCount,reportBase;
    uint claimBase,headers,stage,rowSize;
    float offset,correlation;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> source;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> cache;
[[vk::binding(2,0)]] StructuredBuffer<uint4> links;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> stream;

uint manifold(uint i) { return p.bodies*8+p.links+i*7; }
uint pointBase() { return manifold(p.patches); }
float4 pointAt(uint i) { return asfloat(source[pointBase()+2*i]); }
uint historyIndex(uint i) { return source[p.indexBase+i/4][i%4]; }
#include "ContactFriction.slangh"
#include "ContactReports.slangh"

Body pose(uint id)
{
    Body b=(Body)0;
    if(id<p.bodies)
    {
        b.pos=asfloat(source[8*id].xyz);
        b.q=asfloat(source[8*id+1]);
    }
    else
    {
        uint at=11*(id-p.bodies)+2;
        b.pos=asfloat(links[at].xyz);
        b.q=asfloat(links[at+1]);
    }
    return b;
}
void fail() { InterlockedOr(stream[0].x,65536u); }
void claim(uint i)
{
    uint bit=1u<<(i%32),old;
    InterlockedOr(stream[p.claimBase+i/128][(i/32)%4],bit,old);
    if((old&bit)!=0) fail();
}

void validate(uint m)
{
    uint4 span=source[m+2];
    uint n=source[m+1].w,first=source[m+6].z,flags=source[m].w;
    if(((flags&2)!=0 && (flags&4)==0) || span.y>p.indices || span.z>p.indices-span.y)
    { fail(); return; }
    if(n!=0 && first!=0xffffffffu)
    {
        if(first>p.forceCount || n>p.forceCount-first) { fail(); return; }
        for(uint j=0;j<n;++j) claim(first+j);
    }
    if(span.w!=0xffffffffu)
    {
        if(span.w>=p.reportCount) { fail(); return; }
        claim(p.forceCount+span.w);
    }
    for(uint j=0;j<span.z;++j)
    {
        uint index=historyIndex(span.y+j);
        if(index>=p.previousCount) { fail(); return; }
        uint old=(p.previousBase+index)*10;
        uint4 meta=cache[old+8];
        if(meta.x>2 || meta.y>1) { fail(); return; }
        if(meta.x==0 || meta.y!=0) continue;
        if(!all(isfinite(asfloat(cache[old].xyz))) || !all(isfinite(asfloat(cache[old+1].xyz)))) fail();
        for(uint k=0;k<meta.x;++k)
            if(!all(isfinite(asfloat(cache[old+2+k].xyz))) || !all(isfinite(asfloat(cache[old+4+k].xyz)))) fail();
    }
}

// The source cache belongs to this lane until the next frame. Return
// Dy::ConstraintWriteback there and keep the device history slot empty.
void reportJoint(uint i)
{
    uint h=p.headers+9*i;
    uint4 span=stream[h+1];
    float3 linear=0,angular=0;
    for(uint k=0;k<span.y;++k)
    {
        uint r=span.z+11*k;
        if((stream[r+5].x&16)==0) continue;
        float impulse=asfloat(stream[r+5].y);
        linear=mad(asfloat(stream[r].xyz),impulse,linear);
        angular=mad(asfloat(stream[r+6].xyz),impulse,angular);
    }
    float4 a=asfloat(stream[h+4]);
    angular-=cross(a.xyz,linear);
    bool broken=stream[h+6].z!=0 &&
        (sqrt(inner(linear,linear))>a.w || sqrt(inner(angular,angular))>asfloat(stream[h+5].w));
    if(!all(isfinite(linear)) || !all(isfinite(angular))) { fail(); return; }
    uint at=pointBase()+2*p.points+10*i;
    source[at]=uint4(asuint(linear),uint(broken));
    source[at+1]=uint4(asuint(angular),i+1);
    cache[(p.currentBase+i)*10+8]=0;
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.rowSize;
    if(i>=p.patches) return;
    uint status;
    InterlockedOr(stream[0].x,0,status);
    if(status!=0) return;
    uint m=manifold(i);
    if(source[m].w==0x80000000u)
    {
        if(p.stage==2) reportJoint(i);
        return;
    }
    if(p.stage==0) { validate(m); return; }
    uint c=pointBase()+2*p.points+10*i;
    if(p.stage==1)
    {
        uint4 ids=source[m],span=source[m+2];
        uint count=source[m+1].w;
        Body a=pose(ids.x),b=pose(ids.y);
        float4 normal=asfloat(source[m+3]);
        Anchors f=correlate(a,b,normal.xyz,span,count,ids.w,p.offset+asfloat(source[m+4].x));
        source[c]=asuint(float4(f.nA,0));
        source[c+1]=asuint(float4(f.nB,0));
        source[c+2]=asuint(float4(f.a0,0));
        source[c+3]=asuint(float4(f.a1,0));
        source[c+4]=asuint(float4(f.b0,0));
        source[c+5]=asuint(float4(f.b1,0));
        source[c+6]=f.count>0?asuint(float4(rotate(a.q,f.a0)+a.pos,0)):uint4(0);
        source[c+7]=f.count>1?asuint(float4(rotate(a.q,f.a1)+a.pos,0)):uint4(0);
        source[c+8]=uint4(f.count,0,f.id0,f.id1);
        source[c+9]=uint4(span.w,count!=0?source[m+6].z:0xffffffffu,0,0);
        return;
    }
    uint dst=(p.currentBase+i)*10;
    for(uint j=0;j<10;++j) cache[dst+j]=source[c+j];
    writeBack(p.headers+9*i,dst,p.headers+9*p.patches,8);
}
