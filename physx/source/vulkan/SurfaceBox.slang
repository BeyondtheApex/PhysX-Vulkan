// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// femClothPrimitives.cu, convexTriangle.cuh and contactReduction.cuh.
// Four independent 16-lane tiles. Workgroup barriers include padded tiles,
// so neither the subgroup width nor subgroup partitioning affects the result.
#include "SurfaceRows.slangh"
#include "BoxTopology.slangh"
// Transform the mesh separately from the translation. The vertex
// transform rounds the scaled vector before accumulating the cross term.
float3 localVertex(float4 q,float3 x)
{
    float3 v=x*2.f;
    float m=fma(q.w,q.w,-.5f);
    float3 first=fma(wedge(q.xyz,v),q.www,v*m);
    return fma(q.xyz,inner(q.xyz,v).xxx,first);
}
struct ClipPlane { float3 u,v,w; };
ClipPlane frame(float3 n)
{
    ClipPlane m;
    if(abs(n.z)<=.9999f)
    {
        float x=-n.y,y=n.x,h=1.f/(1.f+n.z),r=h*x*y;
        m.u=float3(fma(h*x,x,n.z),r,y);
        m.v=float3(r,fma(h*y,y,n.z),-x);
        m.w=float3(-y,x,n.z);
    }
    else
    {
        float3 u=float3(0,1,-1),v=float3(0,1,0)-n;
        float f=-2.f/sq(v);
        float3 g=f*v,k=(-f*inner(u,v))*v;
        m.u=fma(u,k.xxx,v*g.x)-u*u.x;
        m.v=fma(u,k.yyy,v*g.y)-u*u.y;
        m.w=fma(u,k.zzz,v*g.z)-u*u.z;
        m.u.x+=1; m.v.y+=1; m.w.z+=1;
    }
    return m;
}
float3 project(ClipPlane m,float3 v)
{
    return fma(m.w,v.zzz,fma(m.u,v.xxx,m.v*v.y));
}
float3 restore(ClipPlane m,float3 v)
{
    return float3(inner(m.u,v),inner(m.v,v),inner(m.w,v));
}
struct Selection { uint2 faces; float3 axis; };
static const uint none=0xffffffffu;
Selection selectFaces(float3 a,float3 b,float3 c,float3 n,float3 h,float reach)
{
    Selection s;
    s.faces=none;
    s.axis=0;
    float3 lo=min(a,min(b,c)),hi=max(a,max(b,c));
    if(any(lo>h+reach) || any(-hi>h+reach)) return s;
    float d=inner(n,a),r=inner(abs(n),h);
    if(-r>d+reach || d>r+reach) return s;
    float sep=-3.402823466e38f;
    [unroll] for(uint i=0;i<6;++i)
    {
        float3 v=normals[i];
        float t=min(inner(a,v),min(inner(b,v),inner(c,v)))-inner(h,abs(v));
        if(t>sep) { sep=t; s.faces.x=i; s.axis=v; }
    }
    // Cloth uses the face and triangle axes. A triangle-axis winner
    // may require clipping two adjacent reference polygons.
    if(-r-d<=sep) return s;
    s.axis=-n;
    float best=-2;
    [unroll] for(uint i=0;i<6;++i)
    {
        float dotN=inner(normals[i],s.axis);
        if(dotN>best) { best=dotN; s.faces.x=i; }
    }
    float edgeBest=best*best,adjacent=-1;
    uint2 winner=none;
    [unroll] for(uint i=0;i<12;++i)
    {
        uint2 e=edges[i];
        float dp=inner(normals[e.x]+normals[e.y],s.axis);
        if(dp>0 && dp*dp>edgeBest*2) { winner=e; edgeBest=dp*dp*.5f; }
        if(any(e==s.faces.x) && dp*dp>adjacent)
        {
            s.faces.y=e.x==s.faces.x?e.y:e.x;
            adjacent=dp*dp;
        }
    }
    if(winner.x!=none)
        s.faces=inner(normals[winner.x],s.axis)>inner(normals[winner.y],s.axis)?winner:winner.yx;
    return s;
}
bool crossing(float2 a,float2 b,float2 x)
{
    if(a.y==b.y || x.y<min(a.y,b.y) || x.y>max(a.y,b.y)) return false;
    float dy=a.y-b.y;
    float left=fma(x.y-b.y,a.x-b.x,(b.x+1.1920928955078125e-7f)*dy);
    return dy>0?left>=x.x*dy:left<=x.x*dy;
}
float area(float2 a,float2 b,float2 c)
{
    float2 x=a-c,y=b-c;
    return fma(x.x,y.y,-x.y*y.x);
}
bool intersectEdges(float3 a,float3 b,float3 c,float3 d,out float3 x,out float3 y)
{
    x=y=0;
    float h=area(c.xy,d.xy,a.xy),k=area(c.xy,d.xy,b.xy);
    float f=area(a.xy,b.xy,c.xy),g=area(a.xy,b.xy,d.xy);
    if(h*k>=0 || f*g>=0) return false;
    x=fma((b-a),(-h*(1.f/(k-h))).xxx,a);
    y=fma((d-c),(-f*(1.f/(g-f))).xxx,c);
    return true;
}
float3 barycentric(float3 a,float3 b,float3 c,float3 pt)
{
    float3 v=b-a,w=c-a,x=pt-a;
    float r=sq(v),s=inner(v,w),t=sq(w),m=inner(v,x),k=inner(w,x);
    float det=fma(r,t,-s*s);
    precise float2 uv=float2(fma(t,m,-s*k),fma(r,k,-s*m))*(1.f/det);
    precise float first=1.f-uv.x-uv.y;
    return float3(first,uv);
}

// Each tile has four corner tests and twelve possible edge crossings.
// Use their original order for exact ties, independent of execution order.
groupshared float4 hit[64];
groupshared uint valid[64];
groupshared uint selected[4],offsets[4];
groupshared uint2 facets[4];
groupshared float3 direction[4];
uint reduceFace(uint base,float3 n)
{
    uint mask=0;
    for(uint i=0;i<16;++i)
        if(valid[base+i]!=0) mask|=1u<<i;
    if(countbits(mask)<=5) return mask;
    uint keep=mask;
    for(uint m=mask;m!=0;m&=m-1)
    {
        uint i=firstbitlow(m);
        float4 a=hit[base+i];
        for(uint k=mask;k!=0;k&=k-1)
        {
            uint j=firstbitlow(k);
            float4 b=hit[base+j];
            if(sq(a.xyz-b.xyz)<1.e-8f && (b.w<a.w || (a.w==b.w && j>i)))
                keep&=~(1u<<i);
        }
    }
    if(countbits(keep)<=5) return keep;
    uint chosen=0;
    float3 start=0,axisN=0;
    for(uint step=0;step<5;++step)
    {
        uint pick=0;
        float best=-3.402823466e38f;
        float3 pointPicked=0;
        for(uint k=keep&~chosen;k!=0;k&=k-1)
        {
            uint i=firstbitlow(k);
            float4 cp=hit[base+i];
            float3 projected=cp.xyz-n*inner(n,cp.xyz);
            float score=cp.w;
            if(step==1) score=sqrt(sq(projected-start));
            if(step==2) score=inner(axisN,projected-start);
            if(step==3) score=-inner(axisN,projected-start);
            if(step==4) score=-cp.w;
            if(score>best)
            {
                pick=i;
                pointPicked=projected;
                best=score;
            }
        }
        chosen|=1u<<pick;
        if(step==0) start=pointPicked;
        if(step==1) axisN=wedge(n,pointPicked-start);
    }
    return chosen;
}

[numthreads(64,1,1)]
void main(uint3 group:SV_GroupID,uint tid:SV_GroupIndex)
{
    uint tile=tid/16,lane=tid%16,base=tile*16;
    uint pairId=(group.x+p.row*group.y)*4+tile;
    bool live=pairId<p.tris*p.boxes;
    uint j=live?pairId%p.tris:0;
    uint at=boxBase(live?pairId/p.tris:0);
    uint4 face=pins[triBase()+j];
    float4 center=asfloat(pins[at]),q=asfloat(pins[at+1]),mat=asfloat(pins[at+2]);
    float3 h=asfloat(pins[at+3].xyz);
    float4 inv=conjugateBox(q);
    float3 offset=boxRotate(inv,-center.xyz);
    float3 a=localVertex(inv,state[face.x].xyz)+offset;
    float3 b=localVertex(inv,state[face.y].xyz)+offset;
    float3 c=localVertex(inv,state[face.z].xyz)+offset;
    float3 n=wedge(b-a,c-a);
    float mag=sq(n);
    if(mag>0) n*=rsqrt(mag);
    if(lane==0)
    {
        facets[tile]=none;
        direction[tile]=float3(0,0,1);
        if(live && mag>0 && !(filtered(face.x) && filtered(face.y) && filtered(face.z)))
        {
            Selection choice=selectFaces(a,b,c,n,h,center.w);
            facets[tile]=choice.faces;
            direction[tile]=choice.axis;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    float3 axisN=direction[tile];
    ClipPlane m=frame(axisN);
    float3 u=project(m,a),v=project(m,b),w=project(m,c);
    for(uint pass=0;pass<2;++pass)
    {
        uint f=facets[tile][pass];
        float3 weights=0,normal=0;
        float sep=0;
        valid[tid]=0;
        if(f!=none)
        {
            uint k=lane%4;
            float3 corner=corners[polygons[f][k]]*h;
            float3 start=project(m,corner),pt=0,deltaPos=0;
            bool inside=false;
            if(lane<4)
            {
                inside=(crossing(u.xy,v.xy,start.xy)!=crossing(v.xy,w.xy,start.xy))!=crossing(w.xy,u.xy,start.xy);
                pt=fma(-n,(inner(n,corner)-inner(n,a)).xxx,corner);
                deltaPos=corner-pt;
            }
            else
            {
                uint side=lane/4;
                float3 end=project(m,corners[polygons[f][(k+1)%4]]*h);
                float3 p0,p1;
                inside=intersectEdges(start,end,side==1?u:(side==2?v:w),side==1?w:(side==2?u:v),p0,p1);
                pt=restore(m,p1);
                deltaPos=restore(m,p0)-pt;
            }
            bool positive=inner(deltaPos,normals[f])<0;
            float len2=sq(deltaPos);
            if(inside && (!positive || len2<=center.w*center.w))
            {
                weights=barycentric(a,b,c,pt);
                if(all(weights>=-.0001f) && all(weights<=1.0001f))
                {
                    precise float magnitude=sqrt(len2);
                    sep=(positive?1.f:-1.f)*magnitude;
                    normal=len2>0?deltaPos*((positive?1.f:-1.f)*inverseLength(magnitude)):float3(0);
                    hit[tid]=float4(pt,sep);
                    valid[tid]=1;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if(lane==0)
        {
            uint bits=reduceFace(base,axisN);
            selected[tile]=bits;
            if(bits!=0)
            {
                uint ticket;
                InterlockedAdd(pins[0].x,countbits(bits),ticket);
                offsets[tile]=ticket;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if((selected[tile]&(1u<<lane))!=0)
        {
            float3 world=boxRotate(q,normal);
            float mu=friction(mat.x,asfloat(face.w),asuint(mat.y));
            precise float pen=(sep-mat.z)+mass(movement(face.xyz,weights),world);
            uint slot=offsets[tile]+countbits(selected[tile]&((1u<<lane)-1));
            storeRow(slot,0x80000000u|j,world,pen,mu,weights);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
