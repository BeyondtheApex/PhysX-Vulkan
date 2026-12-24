// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// sb_particleContactPrepareLaunch, sb_solveOutputSPDeltaVLaunch and
// sb_solveOutputParticleDeltaVLaunch in softBody.cu. Both sides use the
// same snapshot and force history. Only the final mass/scatter differs.
#include "VolumeGeometry.slangh"
struct Push
{
    uint n,tets,collisionTets,entries,slots,header,contacts,stage;
    uint capacity,active,groups,materials,stride,scratch,row;
    float rest,relaxation;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
// Mapping: volume model, volume positions, volume work.
// Constraint: particle metadata, sorted attributes, volume work.
// Reduction: particle metadata, sorted attributes, particle accumulators.
// Never route fail() through the particle state (it has no error header).
[[vk::binding(0,0)]] StructuredBuffer<uint> data;
[[vk::binding(1,0)]] StructuredBuffer<uint4> state;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> work;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> rows;
#include "VolumeMapping.slangh"

void mapRow(uint at,uint4 pair)
{
    uint cell;
    float4 w;
    if(!mapPoint(pair.y,asfloat(rows[at+1].xyz),cell,w))
    {
        fail(0x200000);
        rows[at].x=0xffffffffu;
        return;
    }
    uint4 ids=tet(cell);
    if(any(ids>=p.n))
    {
        fail(0x200000);
        rows[at].x=0xffffffffu;
        return;
    }
    rows[at].z=data[4*p.tets+cell];
    rows[at+1]=asuint(w);
    rows[at+3]=ids;
    rows[at+4]=0;
}

void addParticle(uint id,float3 v)
{
    uint dst=p.scratch+id;
    for(uint k=0;k<3;++k)
    {
        uint old;
        InterlockedOr(rows[dst][k],0,old);
        for(;;)
        {
            float value=asfloat(old)+v[k];
            if(!isfinite(value)) { fail(0x400000); return; }
            uint prev;
            InterlockedCompareExchange(rows[dst][k],old,asuint(value),prev);
            if(prev==old) break;
            old=prev;
        }
    }
    InterlockedAdd(rows[dst].w,1);
}

void constrain(uint at,uint4 pair)
{
    float4 w=asfloat(rows[at+1]),pen=asfloat(rows[at+2]);
    uint4 ids=rows[at+3];
    float4 a=asfloat(work[1+ids.x]),b=asfloat(work[1+ids.y]);
    float4 c=asfloat(work[1+ids.z]),d=asfloat(work[1+ids.w]);
    float4 masses=float4(a.w,b.w,c.w,d.w);
    float4 tetDelta=combine(a,b,c,d,w);
    float4 particle=asfloat(state[3*p.capacity+pair.x]);
    float3 rel=tetDelta.xyz-particle.xyz;
    float3 normal=-pen.xyz;
    float dn=inner(rel,normal);
    if(p.stage==1)
    {
        uint group=state[4*p.capacity+pair.x/4][pair.x&3]&0xfffffu;
        if(group>=p.groups) { fail(0x400000); rows[at].x=0xffffffffu; return; }
        uint mi=data[1+p.capacity+group];
        if(mi>=p.materials) { fail(0x400000); rows[at].x=0xffffffffu; return; }
        float friction=.5f*(asfloat(pair.z)+asfloat(data[1+p.capacity+p.groups+mi*p.stride]));
        float scale=sqrt(fma(w.w,w.w,sq(w.xyz)));
        float denom=fma(tetDelta.w,scale,particle.w);
        // The narrow phase has already subtracted the contact manager
        // rest distance. Upstream preparation subtracts the volume again.
        float distance=pen.w-dn-p.rest;
        if(!all(isfinite(float3(friction,denom,distance))) || friction<0.f)
        { fail(0x400000); rows[at].x=0xffffffffu; return; }
        rows[at].y=asuint(denom>0.f?1.f/denom:0.f);
        rows[at].z=asuint(friction);
        rows[at+2].w=asuint(distance);
        return;
    }
    if(particle.w==0.f) return;
    float2 applied=asfloat(rows[at+4].xy);
    float inv=asfloat(pair.y),mu=asfloat(pair.z);
    float3 tangent=fma(-dn.xxx,normal,rel);
    precise float mag=sqrt(sq(tangent));
    if(mag>0.f) tangent*=inverseLength(mag);
    float deltaF=max(-applied.x,-(pen.w+dn)*inv);
    applied.x+=deltaF;
    float deltaFr=min(fma(mag,inv,applied.y),applied.x*mu)-applied.y;
    applied.y+=deltaFr;
    // The two upstream solvers contract different products in the
    // subtraction. Keep the other product rounded before the FMA.
    precise float3 normalImpulse=normal*deltaF;
    precise float3 frictionImpulse=tangent*deltaFr;
    float3 volume=fma(normal,deltaF.xxx,-frictionImpulse)*p.relaxation;
    float3 delta=(fma(tangent,deltaFr.xxx,-normalImpulse)*particle.w)*p.relaxation;
    if(!all(isfinite(volume)) || !all(isfinite(delta)) || !all(isfinite(applied)))
    { fail(0x400000); return; }
    rows[at+4].xy=asuint(applied);
    if(deltaF==0.f && deltaFr==0.f) return;
    addParticle(pair.x,delta);
    [unroll] for(uint k=0;k<4;++k)
    {
        if(masses[k]<=0.f || abs(w[k])<=1.e-6f) continue;
        float3 value=volume*(masses[k]*w[k]);
        for(uint j=0;j<3;++j) scatter(ids[k],j,value[j]);
        scatter(ids[k],3,1.f);
    }
}

// CUDA tests one particle per warp. A Vulkan lane walks several tetrahedra,
// so concurrent appends can interleave different particles. Restore particle
// order within each contact tile before the vertex and particle reductions.
// Only store a permutation in the unused fourth word. The contact payload
// and force history remain paired in their original slots.
groupshared uint keys[128],order[128],unsorted;
void prepareOrder(uint lane,uint first,uint count)
{
    uint i=first+lane;
    uint key=0xffffffffu;
    if(lane<count) key=rows[p.contacts+5*i].x;
    keys[lane]=key;
    if(lane==0) unsorted=0;
    GroupMemoryBarrierWithGroupSync();
    if(key<keys[max(lane,1u)-1]) InterlockedOr(unsorted,1u);
    GroupMemoryBarrierWithGroupSync();
    if(unsorted!=0)
    {
        if(lane<count)
        {
            uint rank=0;
            [loop] for(uint j=0;j<count;++j)
                rank+=uint(keys[j]<key || (keys[j]==key && j<lane));
            order[rank]=i;
        }
        GroupMemoryBarrierWithGroupSync();
        if(lane<count) rows[p.contacts+5*i].w=order[lane];
    }
    else if(lane<count) rows[p.contacts+5*i].w=i;
}

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    if(p.stage==4)
    {
        if(id.x==0 && rows[0].x!=0) fail(rows[0].x);
        return;
    }
    if(p.stage==3)
    {
        // ps_accumulateFEMParticleDeltaVLaunch averages contributing
        // contacts across all volumes for each sorted particle.
        uint j=id.x+id.y*p.row;
        if(j>=p.active) return;
        uint4 total=rows[p.scratch+j];
        if(total.w==0) return;
        uint dst=3*p.capacity+j;
        float3 sum=asfloat(work[dst].xyz)+asfloat(total.xyz)*(1.f/float(total.w));
        if(!all(isfinite(sum))) { InterlockedOr(rows[0].x,0x400000); return; }
        work[dst].xyz=asuint(sum);
        return;
    }
    uint2 range=rows[p.header].xy;
    uint i=range.x+id.x+id.y*(65535u*128);
    uint lane=id.x&127,first=i-lane;
    if(first>=range.y) return; // padding in the last indirect dispatch row
    uint count=min(128u,range.y-first);
    bool multiple=p.collisionTets>1 && count>1;
    if(p.stage==1 && multiple) prepareOrder(lane,first,count);
    if(i>=range.y) return;
    if(p.stage==2 && multiple)
    {
        i=rows[p.contacts+5*i].w;
        if(i<first || i>=first+count) { fail(0x400000); return; }
    }
    uint at=p.contacts+5*i;
    uint4 pair=rows[at];
    if(pair.x>=p.active) return;
    if(p.stage==0) mapRow(at,pair);
    else constrain(at,pair);
}
