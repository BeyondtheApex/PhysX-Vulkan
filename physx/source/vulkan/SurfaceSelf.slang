// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// femClothClothMidPhase.cu and FEMClothConstraintPrep.cu
#include "SurfaceDistance.slangh"
struct Push { uint n,tris,capacity,leaves,stage,first,count,row; float distance,filterSq; uint actors,tgs,filters; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<float4> state;
// Cooked faces with edge ownership masks, then binary heap of refitted boxes.
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> tree;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> candidates;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
float3 position(uint i) { return state[i].xyz; }
float3 rest(uint i) { return state[5*p.n+i].xyz; }
float3 lower(uint node) { return asfloat(tree[p.tris+2*node].xyz); }
float3 upper(uint node) { return asfloat(tree[p.tris+2*node+1].xyz); }
void refit(uint i)
{
    uint node=p.first+i;
    float3 a=3.402823466e38f,b=-a;
    if(p.first==p.leaves)
    {
        if(i<p.tris)
        {
            uint3 ids=tree[i].xyz;
            float3 x=position(ids.x),y=position(ids.y),z=position(ids.z);
            a=min(x,min(y,z));
            b=max(x,max(y,z));
            if(!all(isfinite(a)) || !all(isfinite(b))) InterlockedOr(status[0],1024);
        }
    }
    else
    {
        a=min(lower(2*node),lower(2*node+1));
        b=max(upper(2*node),upper(2*node+1));
    }
    tree[p.tris+2*node]=uint4(asuint(a),0);
    tree[p.tris+2*node+1]=uint4(asuint(b),0);
}
void emit(uint4 ids,uint type)
{
    uint slot;
    InterlockedAdd(status[4+type],1,slot);
    if(slot>=p.capacity)
    {
        InterlockedMin(status[4+type],p.capacity);
        InterlockedOr(status[0],128u);
        return;
    }
    candidates[type*p.capacity+slot]=ids;
}
// The vertex owner map follows the contact solver's per-vertex properties.
// Each actor entry contains offset, filter, active edge faces, self flag,
// previous broad phase bounds, refresh request and an activity bit.
uint owner(uint vertex) { return status[17+2*p.n+vertex]; }
uint entry(uint actor) { return 17+3*p.n+12*actor; }
// Immutable sorted filter keys follow both candidate arrays. One key is
// a directed vertex/face or edge-owner/face pair. The high bit identifies
// an actor-wide wildcard, without enumerating every face in that actor.
bool containsKey(uint x,uint y)
{
    uint lo=0,hi=p.filters;
    while(lo<hi)
    {
        uint mid=(lo+hi)>>1;
        uint4 pair=candidates[2*p.capacity+(mid>>1)];
        uint2 key=(mid&1)!=0?pair.zw:pair.xy;
        if(key.x==x && key.y==y) return true;
        if(key.x<x || (key.x==x && key.y<y)) lo=mid+1;
        else hi=mid;
    }
    return false;
}
bool excluded(uint x,uint y,bool edge,uint a,uint b)
{
    uint tag=edge?0x40000000u:0;
    return containsKey(tag|x,y) || containsKey(tag|x,0x80000000u|b) ||
           containsKey(tag|0x80000000u|a,y);
}
bool acceptPair(uint x,uint y,bool edge,out float distance,out float filterSq)
{
    distance=p.distance;
    filterSq=p.filterSq;
    if(p.actors==0)
    {
        if(edge && x<=y) return false;
        if(p.filters!=0 && excluded(x,y,edge,0,0)) return false;
        return true;
    }
    uint v=edge?tree[x].x:x;
    uint a=owner(v),b=owner(tree[y].x);
    if(p.filters!=0 && excluded(x,y,edge,a,b)) return false;
    uint i=entry(a),j=entry(b);
    distance=asfloat(status[i])+asfloat(status[j]);
    if(a==b)
    {
        filterSq=asfloat(status[i+1]);
        return status[i+3]!=0 && (!edge || x>y);
    }
    uint mask=entry(p.actors)+a*((p.actors+31)/32)+(b>>5);
    if((status[mask]&(1u<<(b&31)))!=0) return false;
    // Query the actor with fewer active edge faces. Equal counts keep
    // the pair order of the broad phase, newest shape first.
    if(edge && (status[i+2]>status[j+2] || (status[i+2]==status[j+2] && a<b))) return false;
    if(p.tgs!=0)
    {
        [unroll] for(uint k=0;k<3;++k)
            if(asfloat(status[i+4+k])>asfloat(status[j+7+k])+distance ||
               asfloat(status[j+4+k])>asfloat(status[i+7+k])+distance) return false;
    }
    filterSq=-1.f;
    return true;
}
void vertexTriangle(uint vertex,uint3 tri,float distance,float filterSq)
{
    if(any(tri==vertex)) return;
    float3 v=position(vertex),a=position(tri.x),b=position(tri.y),c=position(tri.z);
    float d=sq(v-nearest(v,a,b,c));
    if(!(d<distance*distance && d>1.e-14f)) return;
    if(filterSq<0) { emit(uint4(vertex,tri),0); return; }
    v=rest(vertex);
    a=rest(tri.x);
    b=rest(tri.y);
    c=rest(tri.z);
    if(min(sq(v-a),min(sq(v-b),sq(v-c)))<=filterSq) return;
    uint4 ids=uint4(vertex,tri);
    if(!(sq(v-nearest(v,a,b,c))>filterSq)) ids.x|=0x80000000u;
    emit(ids,0);
}
float endpoint(float3 x,float3 a,float3 b)
{
    float3 edge=b-a;
    float m=sq(edge);
    float t=m>0?saturate(inner(edge,x-a)/m):.5f;
    return sq(x-fma(b,t.xxx,a*(1.f-t)));
}
bool validRestEdges(uint4 ids,float filterSq)
{
    float3 a=rest(ids.x),b=rest(ids.y),c=rest(ids.z),d=rest(ids.w);
    float2 st;
    float m;
    if(lineLine(a,b,c,d,st,m) && (any(st<0) || any(st>1)))
        m=min(min(endpoint(a,c,d),endpoint(b,c,d)),min(endpoint(c,a,b),endpoint(d,a,b)));
    return m>filterSq;
}
void edgeEdge(uint4 first,uint4 second,float distance,float filterSq)
{
    for(uint i=0;i<3;++i)
    {
        if((second.w&(1u<<i))==0) continue;
        uint2 yz=uint2(second[i],second[(i+1)%3]);
        for(uint j=0;j<3;++j)
        {
            if((first.w&(1u<<j))==0) continue;
            uint4 ids=uint4(first[j],first[(j+1)%3],yz);
            if(any(ids.xy==ids.z) || any(ids.xy==ids.w)) continue;
            float2 st;
            float m;
            if(!lineLine(position(ids.x),position(ids.y),position(ids.z),position(ids.w),st,m) ||
               any(st<1.e-6f) || any(st>1.f-1.e-6f) || !(m<distance*distance && m>1.e-14f)) continue;
            if(filterSq<0) { emit(ids,1); continue; }
            float3 a=rest(ids.x),b=rest(ids.y),c=rest(ids.z),d=rest(ids.w);
            if(min(min(sq(a-c),sq(b-c)),min(sq(a-d),sq(b-d)))<=filterSq) continue;
            if(!validRestEdges(ids,filterSq)) ids.x|=0x80000000u;
            emit(ids,1);
        }
    }
}
// Heap child order is the cooked GPU triangle order. Move to the next
// sibling of the first ancestor that is a left child. No per-thread stack.
uint skip(uint node)
{
    while((node&1u)!=0) node>>=1;
    return node==0?0:node+1;
}
void query(uint i,bool edge)
{
    // Compare a vertex against a whole row of cooked leaves on small meshes.
    if(!edge && p.count>p.n)
    {
        // Keep adjacent leaves together. Descending vertex and leaf order
        // reduces summation differences against the CUDA contact path.
        uint lane=p.count-1-i;
        uint t=lane%p.leaves;
        if(t>=p.tris) return;
        uint vertex=lane/p.leaves;
        float3 x=position(vertex);
        float dist,filter;
        if(all(upper(p.leaves+t)>=x-p.distance) && all(lower(p.leaves+t)<=x+p.distance) &&
           acceptPair(vertex,t,false,dist,filter))
            vertexTriangle(vertex,tree[t].xyz,dist,filter);
        return;
    }
    uint4 tri=0;
    float3 a,b;
    if(edge)
    {
        tri=tree[i];
        if(tri.w==0 || (i==0 && p.actors==0)) return;
        a=lower(p.leaves+i)-p.distance;
        b=upper(p.leaves+i)+p.distance;
    }
    else
    {
        a=position(i)-p.distance;
        b=position(i)+p.distance;
    }
    uint node=1;
    while(node!=0)
    {
        if(all(upper(node)>=a) && all(lower(node)<=b))
        {
            if(node<p.leaves) { node*=2; continue; }
            uint t=node-p.leaves;
            float dist,filter;
            if(t<p.tris && acceptPair(i,t,edge,dist,filter))
            {
                if(!edge) vertexTriangle(i,tree[t].xyz,dist,filter);
                else edgeEdge(tri,tree[t],dist,filter);
            }
        }
        node=skip(node);
    }
}
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+p.row*id.y;
    if(i>=p.count) return;
    if(p.stage==3)
    {
        if(status[entry(i)+10]!=0) InterlockedOr(status[3],1);
        // Static rigid rows are generated once per frame. Their scene
        // budget is independent of the VT and EE contact counters.
        if(p.first!=0)
        {
            uint rows=status[entry(i)+11],prior;
            InterlockedAdd(status[1],rows,prior);
            if(prior>p.capacity || rows>p.capacity-prior) InterlockedOr(status[0],0x4000u);
        }
        return;
    }
    if(status[3]==0) return;
    if(p.stage==4)
    {
        if(i==0) { status[4]=0; status[5]=0; }
        return;
    }
    if(p.stage==0) refit(i);
    else query(i,p.stage==2);
}
