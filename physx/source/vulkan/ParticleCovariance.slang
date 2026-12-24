// SPDX-License-Identifier: Apache-2.0
#define PX_COVARIANCE 1
#include "ParticleNeighborhoodQuery.slangh"
[[vk::binding(3,0)]] RWStructuredBuffer<uint> covariance;

void storeColumn(uint i,float3 column)
{
    covariance[i]=asuint(column.x);
    covariance[i+1]=asuint(column.y);
    covariance[i+2]=asuint(column.z);
}

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint lane=id.x+id.y*p.width;
    if(lane>=p.length) return;
    uint offset=10*lane;
    if(status[0]!=0)
    {
        covariance[offset]=0xffffffff;
        return;
    }
    uint i=p.first+lane;
    Moments m=(Moments)0;
    float4 xi;
    uint dst;
    query(i,m,xi,dst);
    covariance[offset]=dst;
    // Isolated and non-fluid particles get a zero matrix. The next
    // kernel keeps the identity basis and clamps each radius to minimum.
    if(m.total!=0.0f)
    {
        float inv=1.0f/m.total;
        m.sum*=inv;
        m.centered=true;
        query(i,m,xi,dst);
        m.col0*=inv; m.col1*=inv; m.col2*=inv;
    }
    storeColumn(offset+1,m.col0);
    storeColumn(offset+4,m.col1);
    storeColumn(offset+7,m.col2);
}
