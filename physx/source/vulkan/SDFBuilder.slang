// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// SDFConstruction.cu, bvh.cuh, GuDistancePointTriangle.h.
// A complete binary tree uses implicit child indices and no per-thread stack.
// Keep triangle indices in source order. The sign query and closest point
// share a traversal, independent of subgroup width.
#include "VolumeGeometry.slangh"
struct Params
{
    uint3 dims;
    uint count;
    float3 origin;
    uint triangles;
    float3 spacing;
    uint vertices;
    uint stage,base,items,row;
};
struct Box { float4 lo,hi; };
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> mesh;
[[vk::binding(1,0)]] RWStructuredBuffer<Box> tree;
[[vk::binding(2,0)]] RWStructuredBuffer<float> field;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> fixes;

float3 vertex(uint index)
{
    uint offset=3*mesh[3*p.vertices+index];
    return asfloat(uint3(mesh[offset],mesh[offset+1],mesh[offset+2]));
}
uint3 coords(uint i)
{
    uint row=i/p.dims.x;
    return uint3(i%p.dims.x,row%p.dims.y,row/p.dims.y);
}
float3 position(uint i) { return fma(float3(coords(i)),p.spacing,p.origin); }
void leaf(uint i)
{
    float3 a=vertex(3*i),b=vertex(3*i+1),c=vertex(3*i+2);
    Box box;
    box.lo=float4(min(a,min(b,c))-1.e-5f,0);
    box.hi=float4(max(a,max(b,c))+1.e-5f,0);
    tree[p.triangles+i]=box;
}
void merge(uint i)
{
    Box a=tree[2*i],b=tree[2*i+1];
    Box box;
    box.lo=min(a.lo,b.lo);
    box.hi=max(a.hi,b.hi);
    tree[i]=box;
}
float3 segment(float3 x,float3 a,float3 b)
{
    float3 v=b-a;
    float m=sq(v);
    return m>0?fma(v,saturate(inner(x-a,v)/m).xxx,a):a;
}
float3 closest(float3 x,float3 a,float3 b,float3 c)
{
    float3 lo=min(min(a,b),min(c,x)),hi=max(max(a,b),max(c,x));
    float3 size=hi-lo;
    float scale=max(1.e-12f,max(size.x,max(size.y,size.z)));
    float inv=1.f/scale;
    float3 q=(x-lo)*inv;
    a=(a-lo)*inv; b=(b-lo)*inv; c=(c-lo)*inv;
    float3 hit;
    if(sq(wedge(b-a,c-a))==0)
    {
        float3 ab=segment(q,a,b),bc=segment(q,b,c),ca=segment(q,c,a);
        hit=sq(ab-q)<sq(bc-q)?ab:bc;
        if(sq(ca-q)<sq(hit-q)) hit=ca;
    }
    else hit=nearest(q,a,b,c);
    return fma(hit,scale.xxx,lo);
}
// Exact product residuals recover the near-zero 2D edge test without
// requiring shaderFloat64. The final barycentrics are FP32 on both APIs.
float edge(float2 a,float2 b)
{
    precise float x=a.x*b.y,y=a.y*b.x;
    precise float d=x-y;
    if(d==0) return fma(a.x,b.y,-x)-fma(a.y,b.x,-y);
    return d;
}
void castRay(float3 a,float3 b,float3 c,float normal,inout float distance,inout float facing,inout bool border)
{
    float3 bary=float3(edge(c.xy,b.xy),edge(a.xy,c.xy),edge(b.xy,a.xy));
    if(any(bary<0) && any(bary>0)) return;
    float det=bary.x+bary.y+bary.z;
    if(det==0) return;
    float t=inner(bary,float3(a.z,b.z,c.z))/det;
    if(abs(t)>0 && abs(t)<distance)
    {
        distance=abs(t);
        facing=t<0?normal:-normal;
        border=any(bary==0) || abs(facing)<=.01f;
    }
}
bool windingInside(float3 x)
{
    // Ambiguous ray hits use the signed solid angles of all leaves.
    float winding=0;
    [loop] for(uint i=0;i<p.triangles;++i)
    {
        float3 a=vertex(3*i)-x,b=vertex(3*i+1)-x,c=vertex(3*i+2)-x;
        float la=sqrt(sq(a)),lb=sqrt(sq(b)),lc=sqrt(sq(c));
        float y=inner(a,wedge(b,c));
        float denom=la*lb*lc+inner(a,b)*lc+inner(b,c)*la+inner(c,a)*lb;
        if(y!=0 || denom!=0) winding+=atan2(y,denom);
    }
    return winding>3.141592653589793f;
}
void sampleCell(uint i)
{
    float3 x=position(i);
    const float inf=3.402823466e38f;
    float d2=inf;
    float3 hit=inf,signs=0;
    bool3 border=false;
    uint node=1;
    [loop] while(node!=0)
    {
        Box box=tree[node];
        float3 d=clamp(x,box.lo.xyz,box.hi.xyz)-x;
        bool3 rays=abs(d)<hit && d.yzx==0 && d.zxy==0;
        bool test=sq(d)<d2;
        if(test || any(rays))
        {
            if(node<p.triangles) { node*=2; continue; }
            uint offset=3*(node-p.triangles);
            float3 a=vertex(offset),b=vertex(offset+1),c=vertex(offset+2);
            if(test)
            {
                float candidate=sq(closest(x,a,b,c)-x);
                if(!isfinite(candidate)) { field[i]=0; InterlockedOr(fixes[1],1u); return; }
                d2=min(d2,candidate);
            }
            float3 n=wedge(b-a,c-a);
            float m=sq(n);
            if(any(rays) && m>0)
            {
                n*=rsqrt(m);
                a-=x; b-=x; c-=x;
                if(rays.x) castRay(a.yzx,b.yzx,c.yzx,n.x,hit.x,signs.x,border.x);
                if(rays.y) castRay(a.zxy,b.zxy,c.zxy,n.y,hit.y,signs.y,border.y);
                if(rays.z) castRay(a,b,c,n.z,hit.z,signs.z,border.z);
            }
        }
        [loop] while((node&1)!=0) node>>=1;
        if(node!=0) ++node;
    }
    bool inside=all(signs<0);
    if(any(border) || (!inside && any(signs<0))) inside=windingInside(x);
    if(d2==inf) { field[i]=0; InterlockedOr(fixes[1],1u); return; }
    field[i]=inside?-sqrt(d2):sqrt(d2);
}
// A compact list separates the read-only stencil from its corrections.
// Each sample can reserve at most one entry. Min is order independent.
void findHoles(uint i)
{
    uint3 q=coords(i),lo=max(q,1u)-1,hi=min(q+1,p.dims-1);
    float value=field[i],best=abs(value);
    [loop] for(uint z=lo.z;z<=hi.z;++z)
    [loop] for(uint y=lo.y;y<=hi.y;++y)
    [loop] for(uint x=lo.x;x<=hi.x;++x)
    {
        float other=field[x+p.dims.x*(y+p.dims.y*z)];
        if((value<0)==(other<0)) continue;
        float3 d=select(q!=uint3(x,y,z),p.spacing,float3(0));
        float delta=abs(other-value);
        float radius=sqrt(sq(d));
        if(.99f*delta>radius) best=min(best,abs((.99f*(radius/delta))*value));
    }
    if(best<abs(value))
    {
        uint ticket;
        InterlockedAdd(fixes[0],1,ticket);
        fixes[2+2*ticket]=i;
        fixes[3+2*ticket]=asuint(best);
    }
}
void correct(uint i)
{
    uint total=fixes[0];
    if(total==0) return;
    float3 x=position(i);
    float old=field[i],best=old*old;
    [loop] for(uint n=0;n<total;++n)
    {
        float3 d=x-position(fixes[2+2*n]);
        float offset=asfloat(fixes[3+2*n]);
        best=min(best,fma(offset,offset,sq(d)));
    }
    if(best<old*old) field[i]=old<0?-sqrt(best):sqrt(best);
}
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+id.y*p.row;
    if(i>=p.items) return;
    if(p.stage==0) leaf(i);
    else if(p.stage==1) merge(i+p.base);
    else if(p.stage==2) sampleCell(i);
    else if(p.stage==3) findHoles(i);
    else correct(i);
}
