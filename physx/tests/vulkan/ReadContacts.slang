// SPDX-License-Identifier: Apache-2.0
#include "PxVulkanContacts.slangh"
[[vk::binding(0,0)]] ByteAddressBuffer contacts;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> sample;
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    const uint base=32;
    uint3 header=PxVk::header(contacts,base);
    if(header.x!=0 || tid.x>=header.y) return;
    PxVk::ContactPair p=PxVk::pairAt(contacts,base,tid.x);
    uint j=p.patchCount-1,k=6*tid.x;
    PxVk::ContactPatch h=PxVk::patchAt(contacts,p,j);
    PxVk::ContactPoint c=PxVk::pointAt(contacts,p,h,h.first+h.count-1);
    uint n=PxVk::anchorCount(contacts,p,j);
    float3 friction=0;
    if(n>0) friction=PxVk::anchorAt(contacts,p,j,n-1).impulse;
    sample[k]=uint4(p.actor0,p.actor1);
    sample[k+1]=uint4(p.node0,p.node1);
    sample[k+2]=uint4(asuint(h.normal),h.flags);
    sample[k+3]=uint4(asuint(c.position),asuint(c.normalImpulse));
    sample[k+4]=uint4(asuint(c.targetVelocity),c.face);
    sample[k+5]=uint4(asuint(friction),n);
}
