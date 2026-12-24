// SPDX-License-Identifier: Apache-2.0
#include "VolumeRigid.slangh"
#include "VolumeSphere.slangh"

groupshared float3 hullVertex[64];
struct Core { float radius; uint count; };
float coreRadius(Core core) { return core.radius; }
float3 corePoint(Core core,uint id) { return hullVertex[id]; }

float3 difference(Core core,Tetra t,float3 d,out uint id)
{
    float dist=inner(d,hullVertex[0]);
    id=0;
    [loop] for(uint i=1;i<core.count;++i)
    {
        float r=inner(d,hullVertex[i]);
        if(r>dist) { dist=r; id=i; }
    }
    return hullVertex[id]-supportVertex(t,-d);
}
#include "VolumeCore.slangh"

#include "VolumeTransform.slangh"

[numthreads(64,1,1)]
void main(uint3 index:SV_DispatchThreadID,uint lane:SV_GroupIndex)
{
    Core core;
    core.count=uint(asfloat(contacts[p.hull].x));
    core.radius=asfloat(contacts[p.hull].w);
    if(lane<core.count)
    {
        float3 v=asfloat(contacts[p.hull+1+lane].xyz);
        hullVertex[lane]=worldCore(v);
    }
    GroupMemoryBarrierWithGroupSync();
    convexContact(index.x+index.y*p.row,core);
}
