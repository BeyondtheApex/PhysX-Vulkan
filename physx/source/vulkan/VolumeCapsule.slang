// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "VolumeRigid.slangh"
#include "VolumeSphere.slangh"

struct Core
{
    float3 end0,end1;
};
float3 corePoint(Core core,uint id) { return id==0?core.end0:core.end1; }
float3 difference(Core core,Tetra t,float3 d,out uint id)
{
    id=inner(d,core.end1)>inner(d,core.end0)?1:0;
    return corePoint(core,id)-supportVertex(t,-d);
}

float coreRadius(Core core) { return 0; }
#include "VolumeCore.slangh"

[numthreads(64,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    float4 q=p.rotation;
    precise float h=2.f*p.extents.x;
    // Round the rotated half-axis before forming the two support points.
    // Contracting that calculation changes the GJK normal on tilted capsules.
    precise float3 axis=fma(q.xyz,(q.x*h).xxx,float3(h*fma(q.w,q.w,-.5f),q.z*h*q.w,-q.y*h*q.w));
    Core core;
    core.end0=p.originDistance.xyz+axis;
    core.end1=p.originDistance.xyz-axis;
    convexContact(index.x+index.y*p.row,core);
}
