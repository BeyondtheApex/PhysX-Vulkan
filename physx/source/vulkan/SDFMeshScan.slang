// SPDX-License-Identifier: Apache-2.0
#include "SDFMeshScan.slangh"
struct Params { uint count,width,directions,limit,managers; };
[[vk::push_constant]] ConstantBuffer<Params> pc;
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> descriptors;
[numthreads(128,1,1)]
void main(uint lane:SV_GroupIndex)
{
    uint header=7*pc.directions+5*pc.managers;
    uint groups=(pc.managers+127)/128,carry=0;
    for(uint first=0;first<groups;first+=128)
    {
        uint i=first+lane,total;
        uint n=0;
        if(i<groups) n=descriptors[header+1+i].x;
        uint offset=rankRoots(lane,n,total);
        if(i<groups) descriptors[header+1+i]=uint4(n,carry+offset,0,0);
        carry+=total;
    }
    if(lane==0)
    {
        // A shortage must suppress every expansion, including the first
        // block. Preserve the exact demand and the group sums for retry.
        uint blocks=carry>pc.limit ? 0 : (carry+127)/128;
        uint height=max(1u,(blocks+65534)/65535);
        descriptors[header]=uint4((blocks+height-1)/height,height,1,carry);
    }
}
