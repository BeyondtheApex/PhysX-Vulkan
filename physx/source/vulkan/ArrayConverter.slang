// SPDX-License-Identifier: Apache-2.0
// Scalar words keep the output stride at 12 bytes per vector and preserve
// all input bit patterns even on devices that flush FP32 subnormals.
struct Push { uint vertex, normal, outputBase, count; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> vertices;
[[vk::binding(1,0)]] StructuredBuffer<uint> normals;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> packedData;

[numthreads(128,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if(i >= p.count) return;
    [unroll] for(uint k = 0; k < 3; ++k)
    {
        packedData[p.outputBase + 6*i + k] = vertices[p.vertex + 4*i + k];
        packedData[p.outputBase + 6*i + 3 + k] = normals[p.normal + 4*i + k];
    }
}
