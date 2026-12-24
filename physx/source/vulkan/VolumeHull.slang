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

float3 rotateCore(float4 q,float3 v,bool inverse)
{
    precise float w2=fma(q.w,q.w,-.5f);
    precise float3 term=wedge(q.xyz,v)*q.w;
    precise float3 base=fma(v,w2.xxx,inverse?-term:term);
    precise float3 axis=fma(q.xyz,inner(q.xyz,v).xxx,base);
    return axis;
}

[numthreads(64,1,1)]
void main(uint3 index:SV_DispatchThreadID,uint lane:SV_GroupIndex)
{
    Core core;
    core.count=uint(asfloat(contacts[p.hull].x));
    core.radius=asfloat(contacts[p.hull].w);
    if(lane<core.count)
    {
        float3 v=asfloat(contacts[p.hull+1+lane].xyz);
        float3 rotated=rotateCore(p.scaleRotation,2.f*v,false);
        precise float3 scaled=fma(rotated,p.extents,rotated*p.extents);
        precise float3 local=rotateCore(p.scaleRotation,scaled,true);
        hullVertex[lane]=rotateCore(p.rotation,2.f*local,false)+p.originDistance.xyz;
    }
    GroupMemoryBarrierWithGroupSync();
    convexContact(index.x+index.y*p.row,core);
}
