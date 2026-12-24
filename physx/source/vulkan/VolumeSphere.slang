// SPDX-License-Identifier: Apache-2.0
#include "VolumeRigid.slangh"
#include "VolumeSphere.slangh"

[numthreads(128,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    uint i=index.x+index.y*p.row;
    if(i>=p.count) return;
    uint face=p.begin+i;
    Tetra t;
    if(!loadRigidTet(face,t)) return;
    float3 dir,x;
    float sep;
    if(sphereQuery(t,p.originDistance.xyz,p.radius+p.originDistance.w,dir,x,sep))
        writeContact(face,x,-dir,sep-p.radius);
}
