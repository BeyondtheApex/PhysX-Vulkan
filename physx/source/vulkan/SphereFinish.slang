// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "MeshShared.slangh"
#include "Material.slangh"

// Binding 0 points to the material data during validation and publication.
bool validMaterial(uint i)
{
    if(i>=p.entries || i>65535) return false;
    return all(isfinite(asfloat(geometry[2*i]))) && geometry[2*i+1].x<=255 && all(geometry[2*i+1].yzw<=3);
}
[numthreads(32,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint job=group.x+group.y*p.rowSize;
    if(job>=p.pairs) return;
    Query q=queries[job];
    if(p.stage==7) {
        if(lane==0 && (q.flip>1 || !validMaterial(q.sphereMaterial) || !validMaterial(q.meshMaterial)))
            InterlockedOr(scratch[0].x,16u);
        return;
    }
    if(scratch[0].x!=0 || lane>=24) return;
    uint src=manifoldBase()+53*job;
    // In this pass level and parent are report stride and force offset
    // in uint4s. Padded reports expose one reserved slot per patch in
    // the public count without adding phantom solver contacts.
    uint dst=manifoldBase()+53*p.pairs+p.level*job;
    uint forceBase=dst+p.parent;
    uint count=candidates[src+52].w;
    uint padding=p.parent>40 && !isPlane(q) ? candidates[src+51].x : 0;
    uint reported=count+padding;
    if(lane<padding) {
        uint tail=count+lane,face=reported+tail;
        candidates[dst+16+tail]=0;
        candidates[forceBase+(tail>>2)][tail&3]=0;
        candidates[forceBase+(face>>2)][face&3]=0xffffffffu;
    }
    uint4 counts=candidates[src+50];
    uint patch=lane/6,local=lane%6;
    if(local>=counts[patch]) return;
    uint start=0;
    for(uint i=0;i<patch;i++) start+=counts[i];
    uint index=start+local;
    float3 n=rotate(q.meshQ,asfloat(candidates[src+2+12*patch].xyz));
    float n2=inner(n,n);
    n=n2>0 ? n*rsqrt(n2) : float3(0);
    if(isPlane(q)) n=-planeNormal(q);
    if(local==0) {
        uint a=2*q.sphereMaterial,b=2*q.meshMaterial,flags;
        float4 m=combineMaterials(asfloat(geometry[a]),asfloat(geometry[b]),geometry[a+1],geometry[b+1],flags);
        // The SDK writes the sphere material first even for reversed inputs.
        uint at=dst+4*patch;
        candidates[at]=uint4(0x3f800000u);
        candidates[at+1]=asuint(float4(q.flip!=0 ? -n : n,m.z));
        candidates[at+2]=uint4(asuint(m.yxw),start|(counts[patch]<<16)|(flags<<24));
        candidates[at+3]=uint4(uint(!isPlane(q))|(q.sphereMaterial<<16),q.meshMaterial,0,0);
    }
    uint pt=src+2+2*lane;
    float separation=asfloat(candidates[pt].w)-q.shapePos.w;
    float3 anchor=q.shapePos.xyz;
    if(q.meshPos.w>0) anchor+=rotate(q.shapeQ,asfloat(candidates[localBase(job)+lane].xyz));
    float3 world=mad(-n,q.shapePos.w,anchor);
    if(q.hull!=0) {
        world=isPlane(q) ? asfloat(candidates[pt].xyz) :
                           rotate(q.meshQ,asfloat(candidates[pt+1].xyz))+q.meshPos.xyz;
        separation=asfloat(candidates[pt].w);
    }
    candidates[dst+16+index]=asuint(float4(world,separation));
    uint faceSlot=reported+index;
    candidates[forceBase+(index>>2)][index&3]=0;
    candidates[forceBase+(faceSlot>>2)][faceSlot&3]=candidates[pt+1].w;
}
