// SPDX-License-Identifier: Apache-2.0
struct Params
{
    uint count,stride,slots,width;
    uint indices,counts,points,results;
    uint status,stage;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> atlas;
[[vk::binding(1,0)]] StructuredBuffer<uint> request;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> output;
[[vk::binding(3,0)]] RWStructuredBuffer<float4> staged;
#define PX_DIRECT_SDF_QUERY
#include "SDF.slangh"

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.width;
    uint row=i/p.stride;
    if(row>=p.count) return;
    uint n=request[p.counts+row];
    uint col=i-row*p.stride;
    if(p.stage!=0)
    {
        uint status=atlas[0];
        if(i==0 && p.status!=0xffffffffu) output[p.status]=status;
        if(status!=0 || col>=n) return;
        uint dst=p.results+4*i;
        uint4 value=asuint(staged[i]);
        for(uint k=0;k<4;k++) output[dst+k]=value[k];
        return;
    }
    if(col>=n && col!=0) return;
    uint id=request[p.indices+row],base=0;
    if(id<p.slots) base=atlas[1+id];
    if(base==0 || n>p.stride)
    {
        if(col==0) InterlockedOr(atlas[0],(base==0 ? 1u<<24 : 0u)|(n>p.stride ? 1u<<25 : 0u));
        return;
    }
    if(n==0) return;
    uint src=p.points+4*i;
    float3 pos=asfloat(uint3(request[src],request[src+1],request[src+2]));
    if(!all(isfinite(pos))) { InterlockedOr(atlas[0],1u<<26); return; }
    float4 result=sdfEvaluate(sdfLoad(base),pos);
    if(!all(isfinite(result))) { InterlockedOr(atlas[0],1u<<26); return; }
    staged[i]=result;
}
