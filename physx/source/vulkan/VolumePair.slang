// SPDX-License-Identifier: Apache-2.0
// One query per surface vertex. Packed escape links allow traversal
// without a bounded thread stack, dynamic allocation or global barriers.
struct Push
{
    uint vertices,tets,nodes,edges;
    uint row,capacity,src,count;
    uint dst,first,m,c;
    float distance,rest;
    uint pairs,target;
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
float distanceLimit() { return p.distance; }
float filterSquared() { return 0; }
#include "VolumeHit.slangh"
#include "VolumeFilter.slangh"
void consider(uint v,float3 x,float3 rest,uint t,inout Hit best)
{
    uint4 ids=uint4(tree[4*t],tree[4*t+1],tree[4*t+2],tree[4*t+3]);
    uint mask=data[5*p.m+p.first+t]&15;
    if(mask==0 || filtered(v,p.first+t,5*p.m+p.c)) return;
    if(any(ids>=p.vertices)) { fail(1); return; }
    Hit selected;
    if(!query(x,ids+p.dst,0,mask,selected) || selected.dist>=best.dist) return;
    selected.id=p.first+t;
    best=selected;
}
#include "VolumeWalk.slangh"
[numthreads(128,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    uint id=index.x+index.y*p.row;
    if(id>=p.count) return;
    uint v=p.src+id;
    uint owner=data[4*p.m+v];
    if(owner==0xffffffffu || filtered(v,p.c+p.target,5*p.m+p.c)) return;
    if(owner>=p.c) { fail(1); return; }
    float3 x=vertex(v,0);
    if(!all(isfinite(x))) { fail(2); return; }
    Hit best=walk(v,x,0);
    if(best.id==0xffffffffu) return;
    if(!all(isfinite(best.point)) || !all(isfinite(best.normal)) || !isfinite(best.dist)) { fail(2); return; }
    uint ticket;
    InterlockedAdd(output[0].y,1,ticket);
    if(ticket>=p.capacity) { fail(4); return; }
    uint raw=1+3*ticket;
    output[raw]=uint4(owner,best.id,v,0);
    output[raw+1]=asuint(float4(best.point,p.rest));
    output[raw+2]=asuint(float4(best.normal,best.dist));
}
