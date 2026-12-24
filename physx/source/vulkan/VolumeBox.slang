// SPDX-License-Identifier: Apache-2.0
#include "VolumeRigid.slangh"
#include "VolumeSphere.slangh"
#include "BoxTopology.slangh"

// The transform and the vertex numbering are shared by all queries in
// this tile. Load all eight support points before skipping inactive lanes.
groupshared float3 boxVertex[8];
struct Core { float radius; };
float coreRadius(Core core) { return core.radius; }
float3 corePoint(Core core,uint id) { return boxVertex[id]; }

float3 difference(Core core,Tetra t,float3 d,out uint id)
{
    float dist=inner(d,boxVertex[0]);
    id=0;
    [unroll] for(uint i=1;i<8;++i)
    {
        float r=inner(d,boxVertex[i]);
        if(r>dist) { dist=r; id=i; }
    }
    return boxVertex[id]-supportVertex(t,-d);
}
#include "VolumeCore.slangh"

[numthreads(64,1,1)]
void main(uint3 index:SV_DispatchThreadID,uint lane:SV_GroupIndex)
{
    if(lane<8)
    {
        float4 q=p.rotation;
        float3 v=corners[lane]*(2.f*p.extents.xyz);
        precise float w2=fma(q.w,q.w,-.5f);
        precise float3 axis=fma(q.xyz,inner(q.xyz,v).xxx,fma(wedge(q.xyz,v),q.www,v*w2));
        boxVertex[lane]=p.originDistance.xyz+axis;
    }
    GroupMemoryBarrierWithGroupSync();
    Core core;
    core.radius=min(p.extents.x,min(p.extents.y,p.extents.z));
    convexContact(index.x+index.y*p.row,core);
}
