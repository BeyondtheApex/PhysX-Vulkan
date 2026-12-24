// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "MeshShared.slangh"

// Do not modify the source manifold. A later capacity or validation failure
// must leave both the previous frame and the new output untouched.
groupshared uint rejected;
[numthreads(32,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint job=group.x+group.y*p.rowSize;
    if(job>=p.pairs) return;
    Query q=queries[job];
    if(lane==0) {
        scratch[2+job]=0;
        rejected=0;
    }
    if(q.cacheSlot==0 || q.cacheSlot>p.entries) return; // range checked in traversal
    uint src=priorSlot(q);
    uint4 header=geometry[src+51],counts=geometry[src+50];
    float3 pos=asfloat(geometry[src].xyz);
    float4 rotation=asfloat(geometry[src+1]);
    uint priorBase=q.previousBasePlusOne!=0 ? q.previousBasePlusOne-1 : q.base;
    bool invalid=header.x>4 || header.y!=q.manager || header.z!=priorBase ||
                 asfloat(geometry[src].w)!=q.meshPos.w || ((q.meshPos.w>0 || q.hull!=0) && (p.level==0 || p.layoutMode<2)) ||
                 header.w!=asuint(q.shapePos.w) || !all(isfinite(pos)) ||
                 !all(isfinite(rotation)) || abs(dot(rotation,rotation)-1)>0.02;
    for(uint i=0;i<4;i++)
        invalid=invalid || (i<header.x ? (counts[i]==0 || counts[i]>6) : counts[i]!=0);
    if(invalid) {
        if(lane==0) InterlockedOr(scratch[0].x,8u);
        return;
    }

    float3 center=relativeCenter(q);
    float3 delta=abs(center-pos);
    float4 r=relativeRotation(q);
    float alignment=mad(r.w,rotation.w,inner(r.xyz,rotation.xyz));
    if(max(delta.x,max(delta.y,delta.z))>q.shapePos.w*(isPlane(q) ? 0.1 : q.hull!=0 ? 0.2 : 0.02) || alignment<0.9998) return;

    GroupMemoryBarrierWithGroupSync();
    if(lane<24 && lane%6<counts[min(lane/6,3u)]) {
        float4 nd=asfloat(geometry[src+2+2*lane]);
        float3 pointB=asfloat(geometry[src+3+2*lane].xyz);
        // Refresh uses the previous depth for the projection. The new
        // depth is published only after every query has passed validation.
        float3 anchor=center;
        if(q.meshPos.w>0 || q.hull!=0) {
            float3 pointA=asfloat(geometry[priorLocalBase(q)+lane].xyz);
            if(!all(isfinite(pointA))) InterlockedOr(scratch[0].x,8u);
            anchor+=rotate(r,pointA);
        }
        float3 normal=isPlane(q) ? float3(1,0,0) : nd.xyz;
        float3 diff=pointB-mad(-normal,nd.w,anchor);
        float limit=q.shapePos.w*(isPlane(q) ? 0.5 : q.hull!=0 ? 0.8 : 0.05);
        if(!all(isfinite(nd)) || !all(isfinite(pointB))) InterlockedOr(scratch[0].x,8u);
        if(inner(diff,diff)>limit*limit) InterlockedOr(rejected,1u);
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane==0 && rejected==0) scratch[2+job].w=q.cacheSlot;
}
