// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"

struct Params {
    uint capacity,count,vertices,stagedBase;
    uint rowSize,commit,firstDynamic,flagsBase;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> scene;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> tracking;
[[vk::binding(2,0)]] StructuredBuffer<uint4> shapes;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> results;
static const uint INVALID_SHAPE=1u<<27;

float4 staged(uint k)
{
    return asfloat(uint4(tracking[k],tracking[k+1],tracking[k+2],tracking[k+3]));
}

float3 shapeVertex(uint i) { return asfloat(shapes[p.count*6+i].xyz); }
#include "RigidBounds.slangh"

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.y*p.rowSize+tid.x;
    if(i>=p.count) return;
    uint k=i*6,node=shapes[k+1].w;
    if(node==0xffffffffu) return;
    if(node>=p.capacity)
    {
        if(p.commit==0) InterlockedOr(tracking[0],INVALID_SHAPE);
        return;
    }
    uint b=node*14;
    if(p.stagedBase!=0)
    {
        if((tracking[1+(node>>5)]&(1u<<(node&31)))==0) return;
    }
    else
    {
        uint slot=scene[p.capacity*14+node*3].x;
        if(slot==0xffffffffu || slot<p.firstDynamic) return;
    }
    uint dst=i*4,tmp=dst+p.count*4;
    if(p.commit!=0)
    {
        if(tracking[0]!=0) return;
        for(uint j=0;j<4;++j) results[dst+j]=results[tmp+j];
        return;
    }

    uint base=p.stagedBase+node*8;
    float4 worldQ;
    float3 worldP;
    if(p.stagedBase!=0) { worldQ=staged(base); worldP=staged(base+4).xyz; }
    else { worldQ=asfloat(scene[b+7]); worldP=asfloat(scene[b+8].xyz); }
    float4 q;
    float3 pos,lo,hi;
    if((tracking[p.flagsBase+node]&1)==0 || !worldShape(b,k,worldQ,worldP,q,pos,lo,hi))
    {
        InterlockedOr(tracking[0],INVALID_SHAPE);
        return;
    }
    results[tmp]=asuint(q);
    results[tmp+1]=uint4(asuint(pos),0);
    results[tmp+2]=asuint(float4(lo,hi.x));
    results[tmp+3]=uint4(asuint(hi.yz),1,1);
}
