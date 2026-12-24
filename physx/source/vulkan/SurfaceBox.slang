// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// femClothPrimitives.cu, convexTriangle.cuh and contactReduction.cuh.
// Four independent 16-lane tiles. Workgroup barriers include padded tiles,
// so neither the subgroup width nor subgroup partitioning affects the result.
#include "SurfaceClip.slangh"
#include "BoxTopology.slangh"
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
    precise float3 offset=boxRotate(inv,-center.xyz);
    precise float3 a=localVertex(inv,state[face.x].xyz)+offset;
    precise float3 b=localVertex(inv,state[face.y].xyz)+offset;
    precise float3 c=localVertex(inv,state[face.z].xyz)+offset;
    precise float3 n=wedge(b-a,c-a);
    float mag=sq(n);
    if(mag>0) n*=rsqrt(mag);
    if(lane==0)
    {
        facets[tile]=none;
        direction[tile]=float3(0,0,1);
        if(live && mag>0 && !filteredTriangle(face.xyz,pins[at+2].y))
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
            float3 next=corners[polygons[f][(k+1)%4]]*h;
            float4 candidate;
            if(clipCorner(a,b,c,n,u,v,w,m,lane/4,corner,next,normals[f],center.w,candidate,weights,normal,sep))
            {
                hit[tid]=candidate;
                valid[tid]=1;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if(lane==0) selected[tile]=reduceFace(base,axisN);
        GroupMemoryBarrierWithGroupSync();
        // Reserve the four tiles together. Visit higher triangle indices
        // first within each group and keep the original order within a face.
        if(tid==0)
        {
            uint n3=countbits(selected[3]);
            uint n2=n3+countbits(selected[2]);
            uint n1=n2+countbits(selected[1]);
            uint total=n1+countbits(selected[0]);
            if(total!=0)
            {
                uint ticket;
                InterlockedAdd(pins[0].x,total,ticket);
                offsets[3]=ticket;
                offsets[2]=ticket+n3;
                offsets[1]=ticket+n2;
                offsets[0]=ticket+n1;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if((selected[tile]&(1u<<lane))!=0)
        {
            float3 world=boxRotate(q,normal);
            float mu=friction(mat.x,asfloat(face.w),asuint(mat.y));
            precise float pen=(sep-mat.z)+mass(movement(face.xyz,weights),world);
            uint slot=offsets[tile]+countbits(selected[tile]&((1u<<lane)-1));
            storeRow(slot,0x80000000u|j,world,pen,mu,weights,asuint(mat.y),boxRotate(q,hit[tid].xyz)+center.xyz,0x80000000u | (pass<<8) | lane);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
