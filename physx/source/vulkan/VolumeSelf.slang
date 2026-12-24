// SPDX-License-Identifier: Apache-2.0
// One query per surface vertex. Packed escape links allow traversal
// without a bounded thread stack, dynamic allocation or global barriers.
struct Push
{
    uint vertices,tets,nodes,edges;
    uint pairs,row,capacity,flags;
    float distance,filterSq,tolerance;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> tree;
[[vk::binding(1,0)]] StructuredBuffer<uint4> boxes;
[[vk::binding(2,0)]] StructuredBuffer<uint> data;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> output;
void fail(uint code) { InterlockedOr(output[0].x,code); }
float3 vertex(uint id,uint base)
{
    uint i=base+4*id;
    return asfloat(uint3(data[i],data[i+1],data[i+2]));
}
#include "VolumeGeometry.slangh"
float distanceLimit()
{
    if(p.flags==0) return p.distance;
    return 2.f*asfloat(data[9*p.vertices+2*p.tets+2*p.pairs]);
}
#include "VolumeFilter.slangh"
bool filtered(uint v,uint tet) { return filtered(v,tet,9*p.vertices+2*p.tets); }
float filterSquared() { return p.filterSq; }
#include "VolumeHit.slangh"
void consider(uint v,float3 x,float3 rest,uint t,inout Hit best)
{
    uint4 ids=uint4(tree[4*t],tree[4*t+1],tree[4*t+2],tree[4*t+3]);
    uint mask=data[9*p.vertices+t]&15;
    if(mask==0 || any(ids==v) || filtered(v,t)) return;
    if(any(ids>=p.vertices)) { fail(1); return; }
    float stress=asfloat(data[9*p.vertices+p.tets+t]);
    if(!isfinite(stress)) { fail(2); return; }
    if(stress>p.tolerance) return;
    Hit selected,prior;
    if(!query(x,ids,0,mask,selected) || selected.dist>=best.dist) return;
    if(!query(rest,ids,4*p.vertices,15,prior)) return;
    selected.id=t;
    best=selected;
}
#include "VolumeWalk.slangh"
[numthreads(128,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    uint v=index.x+index.y*p.row;
    if(v>=p.vertices) return;
    uint outIndex=1+3*v;
    output[outIndex]=uint4(0xffffffffu);
    uint owner=data[8*p.vertices+v];
    if(owner==0xffffffffu || filtered(v,0xfffffu)) return;
    if(owner>=p.tets) { fail(1); return; }
    float3 x=vertex(v,0),rest=vertex(v,4*p.vertices);
    if(!all(isfinite(x)) || !all(isfinite(rest))) { fail(2); return; }
    Hit best=walk(v,x,rest);
    if(best.id!=0xffffffffu)
    {
        if(!all(isfinite(best.point)) || !all(isfinite(best.normal)) || !isfinite(best.dist)) { fail(2); return; }
        uint ticket;
        InterlockedAdd(output[0].y,1,ticket);
        if(ticket>=p.capacity) { fail(4); return; }
        output[outIndex]=uint4(owner,best.id,v,0);
        output[outIndex+1]=asuint(float4(best.point,0));
        output[outIndex+2]=asuint(float4(best.normal,best.dist));
    }
}
