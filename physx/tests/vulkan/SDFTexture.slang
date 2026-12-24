// SPDX-License-Identifier: Apache-2.0
[[vk::binding(0,0)]] StructuredBuffer<uint> atlas;
[[vk::binding(1,0)]] RWStructuredBuffer<float> output;
#include "SDF.slangh"
[numthreads(64,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint k=id.x*11;
    float3 f=float3(atlas[k+8],atlas[k+9],atlas[k+10])*(1.f/256.f);
    output[id.x]=sdfLinear(k,4,uint3(2,2,2),f);
}
