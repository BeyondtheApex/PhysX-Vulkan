// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define PX_VOLUME_CORE
#include "VolumeRigid.slangh"
#define CORE_POINT_COUNT 4
#include "ConvexCorePoints.slangh"

// The collision vertices are in world space. Gu's tetmesh path leaves
// both shapes in that frame, including the GJK support witnesses.
float3 supportWorld(Shape a,float3 d)
{
    float3 v=coreSupport(a.mesh.x,a.size,coreRotate(conjugate(a.q),d));
    return mad(d,p.radius,coreRotate(a.q,v)+a.pos);
}
groupshared float3 lo,hi;
void findContacts(Shape a,uint i)
{
    uint face=p.begin+i;
    Tetra t;
    if(i>=p.count) return;
    if(!loadRigidTet(face,t)) return;
    float3 low=t.v[0],high=t.v[0];
    [unroll] for(uint j=1;j<4;j++)
    {
        low=min(low,t.v[j]);
        high=max(high,t.v[j]);
    }
    if(any(low>hi) || any(high<lo)) return;
    float3 span=hi-lo;
    float margin=min(span.x,min(span.y,span.z))*.0001;
    Shape b=(Shape)0;
    b.mesh=uint2(6,asuint(margin));
    b.q=float4(0,0,0,1);
    [unroll] for(uint j=0;j<4;j++) b.corners[j]=t.v[j];
    float3 pa,pb,axis;
    if(!convexCoreDistance(a,b,p.radius+margin+p.originDistance.w,pa,pb,axis)) return;
    float4 points[4];
    float3 normal;
    uint n=coreClip(a,b,mad(-axis,p.radius,pa),mad(axis,margin,pb),axis,normal,points);
    if(n==0) return;
    // Validate the entire manifold before publishing any reserved rows.
    [loop] for(uint j=0;j<n;j++)
        if(!all(isfinite(points[j])) || !all(isfinite(normal))) { fail(0x800000); return; }
    uint first;
    InterlockedAdd(contacts[0].x,n,first);
    if(first>=p.slots) { fail(0x1000000); return; }
    // Finish the reserved prefix even on a failed submission. The solver
    // can still visit these rows before the host observes the overflow.
    if(n>p.slots-first) { fail(0x1000000); n=p.slots-first; }
    [loop] for(uint j=0;j<n;j++)
    {
        float4 hit=points[j];
        // convexCoreTetmeshNphase_Kernel32 computes the midpoint before
        // damping only the penetrating separation. softBody.cu flips
        // the writer's -normal back to the rigid-facing normal for FEM.
        float3 x=hit.xyz+normal*hit.w*.5f;
        float d=hit.w<0?hit.w*.4f:hit.w;
        mapRigid(1+4*(first+j),face,x,normal,d,p.rest,p.friction,p.bias,p.mode);
    }
}

[numthreads(64,1,1)]
void main(uint3 index:SV_DispatchThreadID,uint lane:SV_GroupIndex)
{
    Shape a=(Shape)0;
    a.size=p.extents;
    a.mesh=uint2(p.hull,asuint(p.radius));
    a.q=p.rotation;
    a.pos=p.originDistance.xyz;
    if(lane==0)
    {
        status[0]=0;
        [unroll] for(uint k=0;k<3;k++)
        {
            float3 d=0;
            d[k]=1;
            lo[k]=supportWorld(a,-d)[k]-p.originDistance.w;
            hi[k]=supportWorld(a,d)[k]+p.originDistance.w;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    findContacts(a,index.x+index.y*p.row);
    GroupMemoryBarrierWithGroupSync();
    if(lane==0 && status[0]!=0) fail(0x800000);
}
