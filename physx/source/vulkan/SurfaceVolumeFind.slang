// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// sbClothVertCollision, softbodyPrimitives.cu. Keep every qualifying
// vertex / collision-tetrahedron pair, including multiple adjacent faces.
#include "VolumeGeometry.slangh"
struct Push
{
    uint n,m,tets,nodes,edges,first,count,row;
    uint stage,header,capacity,contacts,positions,friction,masks;
    float distance,thickness;
    uint masksBase,maskCount;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> tree;
[[vk::binding(1,0)]] StructuredBuffer<uint4> boxes;
[[vk::binding(2,0)]] StructuredBuffer<float4> state;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> rows;

void fail(uint error) { InterlockedOr(rows[0].x,error); }
struct Hit { float3 point,normal; float squared; };
void face(float3 x,float3 a,float3 b,float3 c,float3 opposite,bool reverse,inout Hit hit)
{
    float3 q=nearest(x,a,b,c);
    float r=sq(q-x);
    if(r<hit.squared)
    {
        float3 n=reverse?wedge(c-a,b-a):wedge(b-a,c-a);
        float len=sq(n);
        n=len>0?n*rsqrt(len):0;
        hit.normal=inner(n,opposite-a)>0?-n:n;
        hit.point=q;
        hit.squared=r;
    }
}

bool filtered(uint v,uint t)
{
    uint lo=0,hi=p.maskCount;
    while(lo<hi)
    {
        uint mid=lo+(hi-lo)/2;
        uint4 r=rows[p.masksBase+mid/2];
        uint2 key=(mid&1)!=0?r.zw:r.xy;
        if(key.x==v && key.y==t) return true;
        if(key.x<v || (key.x==v && key.y<t)) lo=mid+1;
        else hi=mid;
    }
    return false;
}

void consider(uint v,float3 x,uint t)
{
    uint mask=rows[p.masks+t/4][t&3]&15;
    if(mask==0) return;
    if(p.maskCount!=0 && (filtered(v-p.first,t) || filtered(v-p.first,0xffffffffu) || filtered(0xffffffffu,t))) return;
    uint4 ids=uint4(tree[4*t],tree[4*t+1],tree[4*t+2],tree[4*t+3]);
    if(any(ids>=p.m)) { fail(1); return; }
    float3 a=state[2*p.n+ids.x].xyz,b=state[2*p.n+ids.y].xyz;
    float3 c=state[2*p.n+ids.z].xyz,d=state[2*p.n+ids.w].xyz;
    float3 ab=b-a,ac=c-a,ad=d-a;
    float3 n0=wedge(ab,ac),n1=wedge(ac,ad),n2=wedge(ad,ab),n3=wedge(d-b,c-b);
    bool inside=inner(n0,x-a)*inner(n0,ad)>=0 && inner(n1,x-a)*inner(n1,ab)>=0 &&
                inner(n2,x-a)*inner(n2,ac)>=0 && inner(n3,x-b)*inner(n3,a-b)>=0;
    Hit hit;
    hit.point=hit.normal=0;
    hit.squared=3.402823466e38f;
    if((mask&1)!=0) face(x,a,b,c,d,true,hit);
    if((mask&2)!=0) face(x,a,b,d,c,false,hit);
    if((mask&4)!=0) face(x,a,c,d,b,false,hit);
    if((mask&8)!=0) face(x,b,c,d,a,false,hit);
    if(!inside && hit.squared>p.distance*p.distance) return;
    precise float length=sqrt(hit.squared);
    if(!inside && length>1.e-10f)
    {
        float3 direction=(x-hit.point)*inverseLength(length);
        if(inner(direction,hit.normal)>.707f) hit.normal=direction;
    }
    if(!isfinite(length) || !all(isfinite(hit.normal))) { fail(2); return; }
    uint id;
    InterlockedAdd(rows[0].y,1,id);
    if(id>=p.capacity) { fail(0x4000); return; }
    uint at=p.contacts+5*id;
    rows[at]=uint4(v,t,rows[p.friction+v/4][v&3],0);
#ifdef PX_DIAG_SURFACE_VOLUME_REPROJECT
    // Diagnostics only. sbClothVertCollision writes weights to the
    // second barycentric slot, and sb_fem_contact_remap_to_simLaunch
    // then reads their xyz components as a world position.
    float3 r=hit.point-a;
    float det=inner(ab,wedge(ac,ad));
    float y=inner(r,wedge(ac,ad))/det;
    float z=inner(ab,wedge(r,ad))/det;
    float w=inner(ab,wedge(ac,r))/det;
    precise float u=1.f-y;
    u-=z;
    u-=w;
    rows[at+1]=asuint(saturate(float4(u,y,z,w)));
#else
    // mapPoint() needs a world position, independent of the local
    // numbering and embedding of the collision tetrahedron.
    rows[at+1]=asuint(float4(hit.point,0));
#endif
    rows[at+2]=asuint(float4(hit.normal,(inside?-length:length)-p.thickness));
}

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+p.row*id.y;
    if(p.stage!=0)
    {
        if(i!=0) return;
        uint start=rows[0].z,end=min(rows[0].y,p.capacity);
        rows[p.header]=uint4(start,end,0,0);
        rows[0].z=end;
        uint groups=(end-start+127)/128;
        rows[p.header+1]=uint4(min(groups,65535u),(groups+65534)/65535,1,0);
        return;
    }
    if(i>=p.count) return;
    uint v=p.first+i;
    float3 x=asfloat(rows[p.positions+v].xyz);
    if(!all(isfinite(x))) { fail(2); return; }
    uint heads=4*p.tets+p.nodes,slots=heads+2*p.nodes;
    uint edge=tree[heads],steps=0;
    while(edge!=0xffffffffu)
    {
        if(edge>=p.edges || ++steps>p.edges) { fail(1); return; }
        uint b=2*(p.nodes+edge);
        float3 lo=asfloat(boxes[b].xyz),hi=asfloat(boxes[b+1].xyz);
        uint desc=tree[slots+edge];
        edge=tree[slots+p.edges+edge];
        if(sq(clamp(x,lo,hi)-x)>p.distance*p.distance) continue;
        if((desc&1)!=0)
        {
            uint start=desc>>7,count=(desc>>1)&63;
            if(start>=p.tets || count>p.tets-start) { fail(1); return; }
            for(uint j=0;j<count;++j) consider(v,x,start+j);
        }
        else
        {
            uint child=desc>>11;
            if(child>=p.nodes) { fail(1); return; }
            edge=tree[heads+2*child];
        }
    }
}
