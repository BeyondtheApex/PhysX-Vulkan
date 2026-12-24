// SPDX-License-Identifier: Apache-2.0
#include "VolumeRigid.slangh"
#include "VolumeSphere.slangh"

[numthreads(128,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    uint i=index.x+index.y*p.row;
    if(i>=p.count) return;
    uint face=p.begin+i;
    if(staticFiltered(face)) return;
    Tetra t;
    [unroll] for(uint j=0;j<4;++j)
    {
        uint index=data[5*p.tets+2*p.collisionTets+p.entries+4*face+j];
        if(index>=p.m) { fail(0x800000); return; }
        t.v[j]=asfloat(state[2*p.n+index].xyz);
    }
    float3 dir,x;
    float sep;
    if(sphereQuery(t,p.originDistance.xyz,p.radius+p.originDistance.w,dir,x,sep))
        writeContact(face,x,-dir,sep-p.radius);
}
