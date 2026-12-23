// SPDX-License-Identifier: Apache-2.0
// The SDK places face IDs after all force slots, including padding. Scatter the
// valid prefix of each solver slot, even when not all patches are active.
struct Params {
    uint pairs,rowSize,firstState,firstForce;
    uint firstReport,reportWords;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> manifolds;
[[vk::binding(1,0)]] StructuredBuffer<uint> forces;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> reports;

[numthreads(128,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.rowSize;
    if(i>=p.pairs) return;
    uint count=manifolds[p.firstState+53*i].w;
    // bindMeshes has checked that count is at most 24.
    for(uint j=0;j<count;j++)
        reports[p.firstReport+p.reportWords*i+j]=forces[p.firstForce+24*i+j];
}
