// SPDX-License-Identifier: Apache-2.0
#include "ParticleNeighborhoodQuery.slangh"
[[vk::binding(3,0)]] RWStructuredBuffer<float4> result;

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+id.y*p.width;
    if(i>=p.n || status[0]!=0) return;
    Moments m=(Moments)0;
    float4 xi;
    uint dst;
    query(i,m,xi,dst);
    if(m.total>0.0f)
    {
        float factor=4.0f*weight(p.distance*0.5f);
        float blend=min(1.0f,m.total/factor)*p.strength;
        float3 mean=m.sum*(1.0f/m.total);
        xi.xyz=fma(mean-xi.xyz,blend.xxx,xi.xyz);
    }
    result[dst]=xi;
}
