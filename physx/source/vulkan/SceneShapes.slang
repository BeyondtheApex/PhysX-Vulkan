// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
struct Params {
    uint capacity,count,vertices,rowSize;
    uint firstDynamic,total,shapeCapacity,status;
    uint first,end,trees,links;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> scene;
[[vk::binding(1,0)]] StructuredBuffer<uint4> shapes;
[[vk::binding(2,0)]] StructuredBuffer<float4> points;
// Dense SDK results, followed by packed element IDs and one status row.
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> results;
float3 shapeVertex(uint i) { return points[i].xyz; }
#include "RigidBounds.slangh"

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=p.first+tid.x+tid.y*p.rowSize;
    if(i>=p.end) return;
    uint id=results[p.count*4+(i>>2)][i&3];
    if(id>=p.shapeCapacity) { InterlockedOr(results[p.status].x,1u); return; }
    uint k=id*6,node=shapes[k+1].w;
    float4 q;
    float3 pos,lo,hi;
    bool valid;
    if(p.links!=0)
    {
        node^=0x80000000u;
        bool resident=p.firstDynamic==0xffffffffu;
        if(node>=p.links || (resident && p.links-node<4)) { InterlockedOr(results[p.status].x,2u); return; }
        // The input bank's two unused pose rows carry the body-to-actor
        // transform. The output bank contains the integrated COM pose.
        // An edited shape instead references four consecutive committed
        // link rows, starting at its body-to-actor position.
        uint src=resident?node:p.trees+10*node,dst=resident?src+2:src+p.trees+10*p.links;
        valid=worldShapeFromCOM(k,asfloat(scene[dst+1]),asfloat(scene[dst].xyz),
                                asfloat(scene[src+1]),asfloat(scene[src].xyz),q,pos,lo,hi);
    }
    else
    {
        if(node>=p.capacity) { InterlockedOr(results[p.status].x,2u); return; }
        uint b=node*14;
        if(p.firstDynamic==0)
        {
            // A direct write stages world and local poses together. The
            // one-based claim maps a sparse node to its transaction slot.
            if(scene[0].x!=0) return;
            uint slot=scene[1+node].x;
            if(slot==0) return;
            b=p.total+8*(slot-1)-7;
        }
        else if(p.firstDynamic!=0xffffffffu)
        {
            uint slot=scene[p.capacity*14+node*3].x;
            if(slot<p.firstDynamic || slot>=p.total) { InterlockedOr(results[p.status].x,4u); return; }
        }
        valid=worldShape(b,k,asfloat(scene[b+7]),asfloat(scene[b+8].xyz),q,pos,lo,hi);
    }
    if(!valid) {
        InterlockedOr(results[p.status].x,8u);
        return;
    }
    uint dst=i*4;
    results[dst]=asuint(q);
    results[dst+1]=uint4(asuint(pos),0);
    results[dst+2]=asuint(float4(lo,hi.x));
    results[dst+3]=uint4(asuint(hi.yz),1,1);
}
