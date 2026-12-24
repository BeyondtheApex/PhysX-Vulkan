// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// FEMClothExternalSolve.cu, deformableCollision.cuh
#include "SurfaceDistance.slangh"
struct Push { uint n,base,capacity,edge,stage,row; float dt; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> state;
// Global vertex ids. The high bits of x and y mark invalid and colliding pairs.
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> pairs;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> delta;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
// 14 status and swept bound words, 3 indirect arguments, then
// friction and rest distance per vertex for both participating surfaces.
float2 properties(uint i) { return asfloat(uint2(status[17+2*i],status[18+2*i])); }
static const uint mark=0x80000000u;
void fail(uint bit) { InterlockedOr(status[0],bit); }
// The first n vectors remain the count and solve results. Each vertex
// owns an incidence list. A contact stores four next pointers and its
// two interpolation parameters. A null link is zero.
uint head(uint v) { return 4*p.n+v; }
uint node(uint i) { return 5*p.n+6*i; }
uint address(uint link) { return node((link-1)/4)+((link-1)&3); }
uint nextLink(uint link) { return delta[address(link)]; }
uint4 vertices(uint i)
{
    uint4 ids=pairs[p.base+i];
    ids.y&=~mark;
    return ids;
}
bool before(uint a,uint b)
{
    // The four CUDA atomic instructions contribute in corner order
    // within a wave. Break ties with vertex IDs, never the append slot.
    if(((a-1)&3)!=((b-1)&3)) return ((a-1)&3)<((b-1)&3);
    uint4 x=vertices((a-1)/4),y=vertices((b-1)/4);
    // Visit incoming point queries in descending vertex order. Break
    // face and edge ties in forward order.
    if(x.x!=y.x) return p.edge==0?x.x>y.x:x.x<y.x;
    if(x.y!=y.y) return x.y<y.y;
    if(x.z!=y.z) return x.z<y.z;
    return x.w<y.w;
}
// Bottom-up merge sort. Only the vertex owner mutates its list. Equal
// keys contribute identical values, independent of the append order.
uint ordered(uint v)
{
    uint root=delta[head(v)];
    if(root==0) return 0;
    for(uint span=1;;span*=2)
    {
        uint cursor=root,tail=0,runs=0;
        while(cursor!=0)
        {
            ++runs;
            uint left=cursor,remain=0;
            while(cursor!=0 && remain<span) { cursor=nextLink(cursor); ++remain; }
            uint right=cursor,other=span;
            while(remain!=0 || (right!=0 && other!=0))
            {
                bool take=remain!=0;
                if(take && right!=0 && other!=0) take=before(left,right);
                uint chosen=take?left:right;
                if(take) { left=nextLink(left); --remain; }
                else { right=nextLink(right); --other; }
                if(tail!=0) delta[address(tail)]=chosen;
                else root=chosen;
                tail=chosen;
            }
            cursor=right;
        }
        delta[address(tail)]=0;
        if(runs==1) break;
    }
    delta[head(v)]=root;
    return root;
}
float4 basis(float2 st)
{
    precise float4 w=p.edge!=0?float4(1.f-st.x,st.x,st.y-1.f,-st.y):
                               float4(1.f,-(1.f-st.x-st.y),-st.x,-st.y);
    return w;
}
float2 coordinates(uint i) { return asfloat(uint2(delta[node(i)+4],delta[node(i)+5])); }
float3 weighted(float4 w,float3 a,float3 b,float3 c,float3 d)
{
    return fma(w.w.xxx,d,fma(w.z.xxx,c,fma(w.y.xxx,b,w.x*a)));
}
void contact(uint index)
{
    uint4 ids=pairs[index];
    pairs[index].y=ids.y&~mark;
    if((ids.x&mark)!=0) return;
    ids.y&=~mark;
    if(any(ids>=p.n)) { fail(256); return; }
    float4 a=state[ids.x],b=state[ids.y],c=state[ids.z],d=state[ids.w];
    float2 st;
    float distSq=0;
    bool edge=p.edge!=0;
    if(edge)
    {
        // Zero length and parallel pairs have s=0 and are rejected by
        // the original endpoint test. Endpoint hits belong to VT.
        if(!lineLine(a.xyz,b.xyz,c.xyz,d.xyz,st,distSq) ||
           any(st<1.e-6f) || any(st>1.f-1.e-6f)) return;
    }
    else
    {
        st=pointTriangle(a.xyz,b.xyz,c.xyz,d.xyz);
    }
    precise float4 w=basis(st);
    precise float3 disp=weighted(w,a.xyz,b.xyz,c.xyz,d.xyz);
    float distance2=sq(disp);
    float rest=properties(ids.x).y+properties(ids.w).y;
    if(!all(isfinite(w)) || !isfinite(distance2) || !isfinite(distSq) || !isfinite(rest))
    { fail(512); return; }
    if(distance2>rest*rest) return;
    pairs[index].y=ids.y|mark;
    uint i=index-p.base;
    delta[node(i)+4]=asuint(st.x);
    delta[node(i)+5]=asuint(st.y);
    [unroll] for(uint k=0;k<4;++k)
    {
        uint prev;
        InterlockedExchange(delta[head(ids[k])],1+4*i+k,prev);
        delta[node(i)+k]=prev;
    }
}
void countWeights(uint v)
{
    precise float total=0;
    uint link=ordered(v);
    while(link!=0)
    {
        uint i=(link-1)/4;
        float w=abs(basis(coordinates(i))[(link-1)&3]);
        if(w>1.e-3f) total+=w;
        link=nextLink(link);
    }
    if(!isfinite(total)) fail(512);
    delta[4*v+3]=asuint(total);
}
float3 contribution(uint link)
{
    uint i=(link-1)/4,k=(link-1)&3;
    uint4 ids=vertices(i);
    float4 a=state[ids.x],b=state[ids.y],c=state[ids.z],d=state[ids.w];
    float2 st=coordinates(i);
    precise float4 w=basis(st);
    precise float3 disp=weighted(w,a.xyz,b.xyz,c.xyz,d.xyz);
    float rest=properties(ids.x).y+properties(ids.w).y;
    bool edge=p.edge!=0;
    float distSq=sq(disp);
    if(edge)
    {
        float3 path=fma(st.y.xxx,d.xyz-c.xyz,c.xyz)-fma(st.x.xxx,b.xyz-a.xyz,a.xyz);
        distSq=fma(path.z,path.z,fma(path.y,path.y,path.x*path.x));
    }
    precise float3 normal;
    if(distSq<1.e-10f)
    {
        normal=edge?wedge(b.xyz-a.xyz,d.xyz-c.xyz):wedge(c.xyz-b.xyz,d.xyz-b.xyz);
        float m=sq(normal);
        if(!edge && m<1.e-14f) return 0;
        normal*=rsqrt(m);
        if(!edge && inner(normal,a.xyz-b.xyz)<0) normal=-normal;
    }
    else normal=disp*rsqrt(distSq);
    float4 counts=asfloat(uint4(delta[4*ids.x+3],delta[4*ids.y+3],delta[4*ids.z+3],delta[4*ids.w+3]));
    precise float4 weights=counts*float4(a.w,b.w,c.w,d.w)*w;
    // CUDA rounds the second edge weight's product before the first.
    // A vertex-triangle pair has unit first weight and uses the opposite order.
    precise float first=edge?fma(weights.x,w.x,weights.y*w.y):fma(weights.y,w.y,weights.x*w.x);
    precise float denom=fma(weights.w,w.w,fma(weights.z,w.z,first));
    if(denom<1.e-14f) return 0;
    float inv=1.f/denom;
    precise float lambda=(rest-inner(disp,normal))*inv;
    float3 push=lambda*normal;
    float mu=.25f*(properties(ids.x).x+properties(ids.y).x+properties(ids.z).x+properties(ids.w).x);
    uint prev=3*p.n;
    float3 relative=weighted(w,a.xyz-state[prev+ids.x].xyz,b.xyz-state[prev+ids.y].xyz,
                               c.xyz-state[prev+ids.z].xyz,d.xyz-state[prev+ids.w].xyz);
    if(edge)
    {
        float3 initial=fma(w.x.xxx,a.xyz-state[prev+ids.x].xyz,w.y*(b.xyz-state[prev+ids.y].xyz));
        relative=fma(w.w.xxx,d.xyz-state[prev+ids.w].xyz,fma(w.z.xxx,c.xyz-state[prev+ids.z].xyz,initial));
    }
    float3 tangent=fma(-inner(relative,normal).xxx,normal,relative);
    float mag=sq(tangent);
    if(mu!=0 && mag>1.e-14f)
    {
        tangent*=rsqrt(mag);
        float slide=min(max(0.f,inner(relative,tangent)*inv),mu*abs(lambda));
        push=fma(-slide.xxx,tangent,push);
    }
    if(!all(isfinite(push)) || !isfinite(mu) || !isfinite(denom)) { fail(512); return 0; }
    return counts[k]>0?weights[k]*push:float3(0);
}
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint count=status[4+p.edge];
    if(p.stage==0)
    {
        if(id.x!=0) return;
        if(count>p.capacity) { fail(128); count=0; }
        uint groups=(count+127)/128,rows=max(1u,(groups+65534)/65535);
        status[14]=(groups+rows-1)/rows;
        status[15]=rows;
        status[16]=1;
        return;
    }
    if(p.stage==1)
    {
        uint index=id.x+128*status[14]*id.y;
        if(index<count && count<=p.capacity) contact(p.base+index);
        return;
    }
    uint i=id.x+p.row*id.y;
    if(i>=p.n) return;
    if(p.stage==4) { countWeights(i); return; }
    if(p.stage==2)
    {
        precise float3 sum=0;
        uint link=delta[head(i)];
        while(link!=0)
        {
            precise float3 term=contribution(link);
            sum+=term;
            link=nextLink(link);
        }
        if(!all(isfinite(sum))) fail(512);
        delta[4*i]=asuint(sum.x);
        delta[4*i+1]=asuint(sum.y);
        delta[4*i+2]=asuint(sum.z);
        return;
    }
    float4 value=asfloat(uint4(delta[4*i],delta[4*i+1],delta[4*i+2],delta[4*i+3]));
    if(value.w!=0)
    {
        float3 dx=value.xyz*(1.f/value.w);
        float3 pos=state[i].xyz+dx;
        float3 vel=fma(dx,(1.f/p.dt).xxx,state[p.n+i].xyz);
        float3 accumulated=state[2*p.n+i].xyz+dx;
        if(!all(isfinite(pos)) || !all(isfinite(vel)) || !all(isfinite(accumulated))) { fail(512); return; }
        state[i].xyz=pos;
        state[p.n+i].xyz=vel;
        state[2*p.n+i].xyz=accumulated;
    }
    [unroll] for(uint j=0;j<4;++j) delta[4*i+j]=0;
    delta[head(i)]=0;
}
