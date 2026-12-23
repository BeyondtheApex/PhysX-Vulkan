// SPDX-License-Identifier: Apache-2.0
struct Push { uint capacity,first,count,row; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> state;
[[vk::binding(1,0)]] StructuredBuffer<uint> status;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> positions;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> velocities;

// A failed system must publish nothing, including its otherwise valid slices.
[numthreads(128,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.row;
    if(i>=p.count || status[0]!=0) return;
    positions[i]=state[p.first+i];
    velocities[i]=state[p.capacity+p.first+i];
}
