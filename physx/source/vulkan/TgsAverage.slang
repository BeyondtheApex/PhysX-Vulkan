// SPDX-License-Identifier: Apache-2.0
// TGS body velocity averaging. Keep the upstream packed 3 x float4 batch layout
// (32 records per tile) independent of the hardware subgroup width.
struct Params {
    uint bodies, start, articulations, slabs, averageBase, outputBase, lanes;
    uint rowSize, checkStatus;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> velocities;
[[vk::binding(1,0)]] StructuredBuffer<uint> references;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> active;
[[vk::binding(3,0)]] StructuredBuffer<uint> status;

groupshared float4 a[128];
groupshared float2 b[128];
groupshared uint valid[128];

[numthreads(128,1,1)]
void main(uint3 tid : SV_DispatchThreadID, uint local : SV_GroupIndex)
{
    if (p.checkStatus != 0 && status[0] != 0) return;
    uint index = tid.x+tid.y*p.rowSize;
    uint body = index / p.lanes;
    uint lane = local % p.lanes;
    uint total = p.start + p.bodies;
    uint outputIndex = p.outputBase + p.start + body;
    float4 base0 = 0.0, base1 = 0.0;
    float4 delta0 = 0.0;
    float2 delta1 = 0.0;
    uint found = 0;
    if (body < p.bodies) {
        base0 = velocities[outputIndex];
        base1 = velocities[outputIndex+total];
        for (uint s = lane; s < p.slabs; s += p.lanes) {
            uint slot = body*p.slabs+s;
            if (references[slot] != 0xffffffffu) {
                uint src = p.averageBase + 96*(slot/32) + slot%32;
                delta0 += velocities[src] - base0;
                delta1 += velocities[src+32].xy - base1.xy;
                found = 1;
            }
        }
    }
    // All lanes, including the tail, must reach the same barriers. An ordered
    // half-tree yields the same addition order as CUDA's lane-zero XOR reduction.
    a[local] = delta0;
    b[local] = delta1;
    valid[local] = found;
    // Complete SSBO reads in every lane before the leader overwrites a velocity.
    AllMemoryBarrierWithGroupSync();
    for (uint radius = p.lanes/2; radius != 0; radius >>= 1) {
        if (lane < radius) {
            a[local] += a[local+radius];
            b[local] += b[local+radius];
            valid[local] |= valid[local+radius];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (body < p.bodies && lane == 0 && valid[local] != 0) {
        uint count = 0;
        for (uint word=0; word<(p.slabs+31)/32; ++word) {
            uint i = p.start + body + word*(total+p.articulations);
            count += countbits(active[i]);
            active[i] = 0;
        }
        float inv = 1.0f / float(max(1u,count));
        precise float4 next0 = base0 + a[local]*inv;
        precise float2 next1 = base1.xy + b[local]*inv;
        velocities[outputIndex] = next0;
        velocities[outputIndex+total] = float4(next1,base1.zw);
    }
}
