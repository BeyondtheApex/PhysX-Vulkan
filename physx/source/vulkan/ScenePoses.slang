// SPDX-License-Identifier: Apache-2.0
struct Params { uint hostCount,residentCount,rowSize; };
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> shapes;
[[vk::binding(1,0)]] StructuredBuffer<uint2> packet;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> poses;

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.rowSize;
    if(i>=p.residentCount) return;
    uint2 entry=packet[p.hostCount*4+i];
    uint src=entry.x*4,dst=(p.hostCount+i)*2;
    poses[dst]=shapes[src];
    poses[dst+1]=uint4(shapes[src+1].xyz,entry.y);
}
