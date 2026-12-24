// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// convexCoreClothmeshNphase_Kernel32 tests both sides of the moving
// triangle. Reuse the same support and contact reduction as rigid meshes.
#include "SurfaceClip.slangh"
#include "SurfaceWitness.slangh"
#define CORE_POINT_COUNT 3
#define CORE_SURFACE_QUERY
#include "ConvexCorePoints.slangh"

float3 extentPoint(Shape s,float3 d)
{
    float3 x=coreSupport(s.mesh.x,s.size,coreRotate(conjugate(s.q),d));
    return mad(d,asfloat(s.mesh.y),coreRotate(s.q,x)+s.pos);
}

[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint index=tid.x+tid.y*p.row;
    if(index<tid.x || index>=p.tris*p.cores) return;
    uint triangle=index%p.tris;
    uint4 face=pins[triBase()+triangle];
    uint at=boxBase(0)-4*(p.cores-index/p.tris);
    uint mode=pins[at+2].y;
    if(filteredTriangle(face.xyz,mode)) return;
    float4 origin=asfloat(pins[at]);
    float4 mat=asfloat(pins[at+2]);
    float4 dims=asfloat(pins[at+3]);
    Shape core=(Shape)0;
    core.size=dims.xyz;
    core.mesh=uint2(uint(dims.w),asuint(mat.w));
    core.pos=origin.xyz;
    core.q=asfloat(pins[at+1]);

    float3 lo=0,hi=0;
    [unroll] for(uint i=0;i<3;i++)
    {
        float3 d=0;
        d[i]=1;
        lo[i]=extentPoint(core,-d)[i]-origin.w;
        hi[i]=extentPoint(core,d)[i]+origin.w;
    }
    Tri t;
    t.a=state[face.x].xyz;
    t.b=state[face.y].xyz;
    t.c=state[face.z].xyz;
    if(any(max(t.a,max(t.b,t.c))<lo) || any(min(t.a,min(t.b,t.c))>hi)) return;
    // Cloth uses the largest padded dimension and a different fraction
    // from the BV32 rigid triangle kernel.
    float margin=highest(hi-lo)*.001f;
    Shape tri=(Shape)0;
    tri.q.w=1;
    tri.corners[0]=t.a;
    tri.corners[1]=t.b;
    tri.corners[2]=t.c;
    tri.mesh=uint2(6,asuint(margin));
    float3 a,b,axis;
    if(!convexCoreDistance(core,tri,mat.w+margin+origin.w,a,b,axis)) return;
    float3 normal;
    float4 pts[4];
    uint count=coreClip(core,tri,mad(-axis,mat.w,a),mad(axis,margin,b),axis,normal,pts);
    if(count==0) return;
    uint ticket;
    InterlockedAdd(pins[0].x,count,ticket);
    float mu=friction(mat.x,asfloat(face.w),mode);
    [loop] for(uint j=0;j<count;j++)
    {
        // Move the mid-point to the rigid witness for both the lever
        // arm and barycentric projection onto the cloth.
        precise float3 separation=normal*pts[j].w;
        float3 anchor=mad(separation,.5f,pts[j].xyz);
        float3 w=terrainWeights(t,anchor);
        precise float pen=(pts[j].w-mat.z)+mass(movement(face.xyz,w),normal);
        storeRow(ticket+j,0x80000000u|triangle,normal,pen,mu,w,mode,anchor,j);
    }
}
