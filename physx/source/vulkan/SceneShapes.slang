// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
struct Params {
    uint capacity,count,vertices,rowSize;
    uint firstDynamic,total,shapeCapacity,status;
    uint first,end,trees,links;
    float ccdStep,ccdOffset;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> scene;
[[vk::binding(1,0)]] StructuredBuffer<uint4> shapes;
[[vk::binding(2,0)]] StructuredBuffer<float4> points;
// Dense SDK results, followed by packed element IDs and one status row.
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> results;
float3 shapeVertex(uint i) { return points[i].xyz; }
#include "RigidBounds.slangh"

float expansion(float3 linear,float3 angular,float3 extents,float offset,float dt,bool hybrid)
{
    precise float translation=hybrid?0.f:length(linear)*dt;
    precise float rotation=(length(angular)*dt)*length(extents);
    precise float value=(translation+offset)+rotation;
    return value;
}

// One compact batch for speculative CCD. A link stores angular, linear
// velocities in that order, while rigid nodes store linear, angular.
// Mirror scenes and unpublished actors supply current SDK inputs inline.
void contactDistance(uint i)
{
    uint base=4*i;
    uint2 route=asuint(points[base].xy);
    float2 step=points[base].zw;
    float3 extents=points[base+1].xyz;
    float3 linear=points[base+2].xyz,angular=points[base+3].xyz;
    if((route.y&11)!=0)
    {
        uint node=route.x;
        if((node&0x80000000u)!=0)
        {
            node^=0x80000000u;
            if(node>=p.links || p.links-node<6) { results[p.status+(i>>2)][i&3]=0xffffffffu; return; }
            linear=asfloat(shapes[node+5].xyz);
            angular=asfloat(shapes[node+4].xyz);
        }
        else
        {
            if(node>=p.capacity) { results[p.status+(i>>2)][i&3]=0xffffffffu; return; }
            uint written=(route.y&8)!=0?scene[14*node+12].w:route.y;
            if((written&1)!=0) linear=asfloat(scene[14*node].xyz);
            if((written&2)!=0) angular=asfloat(scene[14*node+1].xyz);
        }
    }
    results[p.status+(i>>2)][i&3]=asuint(expansion(linear,angular,extents,step.x,step.y,(route.y&4)!=0));
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=p.first+tid.x+tid.y*p.rowSize;
    if(i>=p.end) return;
    if(p.shapeCapacity==0) { contactDistance(i); return; }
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
    if(p.ccdStep>0.f)
    {
        precise float3 extents=(hi-lo)*0.5f;
        const uint b=node*14;
        const float value=expansion(asfloat(scene[b].xyz),asfloat(scene[b+1].xyz),extents,
                                    p.ccdOffset,p.ccdStep,false);
        results[p.status+1+(i>>2)][i&3]=asuint(value);
    }
}
