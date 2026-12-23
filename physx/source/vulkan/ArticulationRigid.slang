// SPDX-License-Identifier: Apache-2.0
// Packed rigid endpoint velocities for the extended solver. One source
// lane per endpoint, one chain per (dynamic body, physical slab).
struct Params
{
    uint bodies,start,groups,patches;
    uint headers,routes,averageBase,outputBase;
    uint first,count,stage,rowSize;
    uint ring,tgs;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> work;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> scratch;
[[vk::binding(2,0)]] RWStructuredBuffer<float4> v;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> refs;

static const uint unused=0xffffffffu;
void fail(uint code) { InterlockedOr(scratch[0].x,code); }
uint lane(uint i,uint side) { return (i/32)*192+i%32+side*96; }
uint result(uint i) { return 4*p.bodies+p.patches+8*i; }

// Velocity and displacement are angular first in the extended solver.
// Its impulse output is free storage until solve overwrites the result.
void unpack(uint at,uint stride,uint dst,uint delta)
{
    float4 a=v[at],b=v[at+stride],c=v[at+2*stride];
    if(!all(isfinite(a)) || !all(isfinite(b)) || !all(isfinite(c))) { fail(8); return; }
    work[dst]=asuint(float4(a.w,b.xy,0));
    work[dst+1]=asuint(float4(a.xyz,0));
    work[delta]=p.tgs!=0?asuint(float4(c.yzw,0)):uint4(0);
    work[delta+1]=p.tgs!=0?asuint(float4(b.zw,c.x,0)):uint4(0);
}
uint terminal(uint key)
{
    // Match the incremental partitioner's circular remap. Reduction order
    // matters even though this is only a permutation of the same values.
    uint slab=key%p.groups;
    uint first=key-slab+slab/p.ring*p.ring;
    uint end=min(first+p.ring,key-slab+p.groups);
    uint next=key;
    do { next=next+1==end?first:next+1; }
    while(next!=key && refs[next]==unused);
    return p.averageBase+96*(next/32)+next%32;
}
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint j=tid.x+tid.y*p.rowSize;
    if(j>=p.count) return;
    uint status;
    InterlockedOr(scratch[0].x,0,status);
    if(status!=0) return;
    if(p.stage==0) { refs[j]=unused; return; }
    if(p.stage==3)
    {
        // Marking always uses the unsplit velocity, before solving any slab.
        if(j<p.start)
        {
            for(uint k=0;k<4;++k) work[4*j+k]=0;
        }
        else unpack(p.outputBase+j,p.bodies,4*j,4*j+2);
        return;
    }
    if(p.stage==4)
    {
        uint dst=refs[j];
        if(dst!=unused)
        {
            uint at=p.outputBase+p.start+j/p.groups;
            v[dst]=v[at];
            v[dst+32]=v[at+p.bodies];
            v[dst+64]=v[at+2*p.bodies];
        }
        return;
    }
    uint i=p.first+j,h=p.headers+9*i;
    if(scratch[h+1].w==0) return;
    uint3 ids=scratch[h].xyz;
    // Contact preparation guarantees at least one link. A patch thus
    // needs at most one rigid lane, including when A and B are swapped.
    uint side=uint(ids.x>=p.bodies);
    uint id=ids[side];
    if(id>=p.bodies || id==0) return;
    if(p.stage==1 && (ids.z>=p.groups || (id<p.start)!=((scratch[h+2].w&(1u<<side))!=0)))
    { fail(16384); return; }
    if(id<p.start) return;
    uint key=(id-p.start)*p.groups+ids.z;
    if(p.stage>=7)
    {
        // The mixed scheduler has already checked exclusivity across
        // both streams. The displacement stays in the same packed lane.
        uint at=result(i)+2*side;
        uint sharedLane=refs[key];
        if(p.stage==7) unpack(sharedLane,32,at,at+4);
        else
        {
            float3 omega=asfloat(work[at].xyz);
            v[sharedLane]=float4(asfloat(work[at+1].xyz),omega.x);
            v[sharedLane+32]=float4(omega.yz,v[sharedLane+32].zw);
        }
        return;
    }
    uint src=lane(i,side);
    if(p.stage==1)
    {
        // Work backwards. Two owners of one body/slab in a partition
        // would race, even if their input lanes are in different tiles.
        uint next;
        InterlockedExchange(refs[key],src,next);
        if(next!=unused && (next/192)*32+next%32<p.first+p.count) fail(16384);
        work[p.routes+i]=uint4(next,0,0,0);
        return;
    }
    uint dst=work[p.routes+i].x;
    if(p.stage==2)
    {
        if(dst==unused) work[p.routes+i].x=terminal(key);
        return;
    }
    uint at=result(i)+2*side;
    if(p.stage==5) { unpack(src,32,at,at+4); return; }
    float3 angular=asfloat(work[at].xyz);
    float3 linear=asfloat(work[at+1].xyz);
    v[dst]=float4(linear,angular.x);
    v[dst+32]=float4(angular.yz,v[src+32].zw);
    v[dst+64]=v[src+64];
}
