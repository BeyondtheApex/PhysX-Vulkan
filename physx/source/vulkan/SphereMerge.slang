// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "MeshShared.slangh"

// The reference groups the compact stream into ordered batches of 32.
// A logical slot is a workgroup index, independent of hardware wave size.
groupshared uint bits;
groupshared uint ids[32];
groupshared float depths[32];
groupshared uint chosen;

uint vote(bool yes,uint lane)
{
    GroupMemoryBarrierWithGroupSync();
    if(lane==0) bits=0;
    GroupMemoryBarrierWithGroupSync();
    if(yes) InterlockedOr(bits,1u<<lane);
    GroupMemoryBarrierWithGroupSync();
    return bits;
}
uint nth(uint mask,uint rank)
{
    for(uint i=0;i<rank;i++) mask&=mask-1;
    return firstbitlow(mask);
}
uint takeFirst(uint mask,uint n)
{
    uint picked=0;
    for(uint i=0;i<n;i++) {
        picked|=mask&(~mask+1u);
        mask&=mask-1;
    }
    return picked;
}
float4 contact(uint id) { return asfloat(candidates[2*(p.capacity+id)]); }

// In sphere local space every point A is the origin. The projected
// distances and signed areas in contactReduceShared are therefore zero.
// The four seeds are the largest separation and the first three other
// slots. Only the first cluster is occupied. It contributes one winner,
// then the two remaining slots are filled by biased depth.
uint reduceSphere(uint mask,uint lane,float depth)
{
    depths[lane]=depth;
    GroupMemoryBarrierWithGroupSync();
    if(lane==0) {
        uint largest=firstbitlow(mask);
        for(uint m=mask;m!=0;m&=m-1) {
            uint i=firstbitlow(m);
            if(depths[i]>depths[largest]) largest=i;
        }
        uint seed=1u<<largest;
        chosen=seed|takeFirst(mask^seed,3);
    }
    GroupMemoryBarrierWithGroupSync();
    float adjusted=depth-(((1u<<lane)&chosen)!=0 ? p.clusterBias : 0);
    GroupMemoryBarrierWithGroupSync();
    depths[lane]=adjusted;
    GroupMemoryBarrierWithGroupSync();
    uint rank=0;
    for(uint m=mask;m!=0;m&=m-1) {
        uint i=firstbitlow(m);
        rank+=uint(depths[i]<adjusted || (depths[i]==adjusted && i<lane));
    }
    return vote((mask&(1u<<lane))!=0 && rank<3,lane);
}

void publishState(uint dst,Query q,uint patches,uint4 counts)
{
    uint old=q.initialState;
    if(q.cacheSlot!=0) old=geometry[priorSlot(q)+52].x;
    uint prev=(old>>8)&255,flags=(old>>16)&255;
    bool hit=patches!=0;
    uint next=(flags&~3u)|(hit ? 2u : 1u);
    uint changed=uint(((flags&2)!=0)!=hit || (flags&3)==0);
    candidates[dst+52]=uint4((prev<<24)|(next<<16)|(patches<<8),changed,uint(prev!=patches),
                            counts.x+counts.y+counts.z+counts.w);
}

[numthreads(32,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint job=group.x+group.y*p.rowSize;
    if(job>=p.pairs || scratch[0].x!=0) return;
    uint4 range=scratch[2+job];
    uint base=p.level+range.z;
    uint dst=p.capacity*4+job*53;
    Query q=queries[job];
    float3 center=relativeCenter(q);
    if(range.w!=0) {
        uint src=priorSlot(q);
        uint4 counts=geometry[src+50];
        if(lane<24 && lane%6<counts[min(lane/6,3u)]) {
            uint offset=2+2*lane;
            float3 normal=asfloat(geometry[src+offset].xyz);
            uint4 point=geometry[src+offset+1];
            float depth=inner(center-asfloat(point.xyz),normal);
            candidates[dst+offset]=asuint(float4(normal,depth));
            candidates[dst+offset+1]=point;
        }
        if(lane==0) {
            candidates[dst]=geometry[src];
            candidates[dst+1]=geometry[src+1];
            candidates[dst+50]=counts;
            candidates[dst+51]=uint4(geometry[src+51].xy,q.base,geometry[src+51].w);
            publishState(dst,q,geometry[src+51].x,counts);
        }
        return;
    }
    uint bit=1u<<lane,lower=bit-1;
    uint count=0;
    for(uint i=0;i<range.x;i+=32) {
        uint id=range.z+i+lane;
        bool valid=false;
        if(i+lane<range.x) valid=(candidates[2*(p.capacity+id)+1].w&0x78000000u)!=0;
        uint selected=vote(valid,lane);
        if(valid) scratch[base+count+countbits(selected&lower)].w=id+1;
        count+=countbits(selected);
    }
    DeviceMemoryBarrierWithGroupSync();

    float4 rotation=relativeRotation(q);
    uint4 counts=0;
    uint patches=0,remaining=count;
    while(patches<4 && remaining!=0) {
        float best=3.402823466e+38;
        uint bestId=0;
        for(uint i=lane;i<count;i+=32) {
            uint entry=scratch[base+i].w;
            if(entry!=0) {
                float d=contact(entry-1).w;
                if(d<best) { best=d; bestId=entry-1; }
            }
        }
        depths[lane]=best;
        ids[lane]=bestId;
        GroupMemoryBarrierWithGroupSync();
        if(lane==0) {
            uint pick=0;
            for(uint j=1;j<32;j++) if(depths[j]<depths[pick]) pick=j;
            chosen=ids[pick];
        }
        GroupMemoryBarrierWithGroupSync();
        float3 normal=contact(chosen).xyz;
        uint mask=0,source=0;
        float depth=0;
        for(uint i=0;i<count;i+=32) {
            uint entry=0;
            if(i+lane<count) entry=scratch[base+i+lane].w;
            bool accept=false;
            if(entry!=0) accept=inner(contact(entry-1).xyz,normal)>0.996194698;
            if(accept) scratch[base+i+lane].w=0;
            ids[lane]=entry;
            uint selected=vote(accept,lane);
            remaining-=countbits(selected);
            while(selected!=0) {
                uint available=~mask;
                uint rank=countbits(available&lower);
                if((available&bit)!=0 && rank<countbits(selected)) {
                    source=ids[nth(selected,rank)]-1;
                    depth=contact(source).w;
                }
                uint n=min(countbits(selected),countbits(available));
                selected^=takeFirst(selected,n);
                mask|=takeFirst(available,n);
                if(countbits(mask)>6) mask=reduceSphere(mask,lane,depth);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        uint slot=dst+2+12*patches+2*countbits(mask&lower);
        if((mask&bit)!=0) {
            float3 direction=rotate(rotation,normal);
            uint face=candidates[2*source+1].x;
            candidates[slot]=asuint(float4(-direction,depth));
            candidates[slot+1]=uint4(asuint(mad(direction,depth,center)),face);
        }
        counts[patches++]=countbits(mask);
        DeviceMemoryBarrierWithGroupSync();
    }
    if(lane==0) {
        if(patches!=0) {
            candidates[dst]=asuint(float4(center,0));
            candidates[dst+1]=asuint(rotation);
        } else if(q.cacheSlot!=0) {
            // The SDK leaves the anchor unchanged on an empty rebuild.
            uint src=priorSlot(q);
            candidates[dst]=geometry[src];
            candidates[dst+1]=geometry[src+1];
        } else {
            candidates[dst]=uint4(0x7f7fffffu,0x7f7fffffu,0x7f7fffffu,0);
            candidates[dst+1]=asuint(float4(0,0,0,1));
        }
        candidates[dst+50]=counts;
        candidates[dst+51]=uint4(patches,q.manager,q.base,asuint(q.shapePos.w));
        publishState(dst,q,patches,counts);
    }
}
