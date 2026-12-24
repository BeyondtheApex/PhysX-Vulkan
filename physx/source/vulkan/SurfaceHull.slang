// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// femClothPrimitives.cu, convexTriangle.cuh and contactReduction.cuh.
#include "SurfaceClip.slangh"
static const float largest=3.402823466e38f;
struct Hull
{
    float4 center,q,mat,rotation;
    float3 scale;
    uint3 count;
    uint vertices,planes,faces,edges,indices;
};
Hull loadHull(uint index)
{
    uint at=hullBase()+index*5;
    Hull h;
    h.center=asfloat(pins[at]);
    h.q=asfloat(pins[at+1]);
    h.mat=asfloat(pins[at+2]);
    h.scale=asfloat(pins[at+3].xyz);
    h.rotation=asfloat(pins[at+4]);
    uint start=topologyBase()+pins[at+3].w;
    h.count=pins[start].xyz;
    h.vertices=start+3;
    h.planes=h.vertices+h.count.x;
    h.faces=h.planes+h.count.y;
    h.edges=h.faces+h.count.y;
    h.indices=h.edges+h.count.z;
    return h;
}
uint indexOf(Hull h,uint k)
{
    return pins[h.indices+k/4][k%4];
}
float3 scaled(Hull h,float3 x)
{
    return boxRotate(conjugateBox(h.rotation),boxRotate(h.rotation,x)*h.scale);
}
float3 unscaled(Hull h,float3 x)
{
    return boxRotate(conjugateBox(h.rotation),boxRotate(h.rotation,x)/h.scale);
}
float3 unitVector(float3 x)
{
    precise float mag=sqrt(sq(x));
    return mag>0?x*inverseLength(mag):float3(0);
}

// In vertex space the nearest point is the projection on the face, or
// the nearest point on an edge whose outward half-space contains x.
float closestPolygon(Hull h,uint i,float3 x,float3 n,float d,out float3 closest)
{
    uint2 f=pins[h.faces+i].xy;
    float best=largest;
    closest=fma(-n,d.xxx,x);
    float3 a=asfloat(pins[h.vertices+indexOf(h,f.x)].xyz);
    for(uint j=0;j<f.y;++j)
    {
        float3 b=asfloat(pins[h.vertices+indexOf(h,f.x+(j+1)%f.y)].xyz);
        if(inner(x-a,unitVector(wedge(n,a-b)))>0)
        {
            float3 ab=b-a;
            float denom=sq(ab);
            float t=denom>0?saturate(inner(x-a,ab)/denom):0;
            float3 candidate=fma(ab,t.xxx,a);
            float dist=sq(candidate-x);
            if(dist<best) { closest=candidate; best=dist; }
        }
        a=b;
    }
    return best==largest?d:sqrt(best);
}
void vertexContact(uint id)
{
    if(id>=p.n*p.hulls) return;
    uint j=id%p.n;
    Hull h=loadHull(id/p.n);
    if(filtered(j,asuint(h.mat.y))) return;
    precise float3 x=unscaled(h,boxRotate(conjugateBox(h.q),state[j].xyz-h.center.xyz));
    float best=largest,depth=-largest;
    float3 closest=0,normal=0;
    for(uint i=0;i<h.count.y;++i)
    {
        float4 plane=asfloat(pins[h.planes+i]);
        float d=inner(x,plane.xyz)+plane.w;
        if(!isfinite(d)) { fail(8192); return; }
        if(d>0)
        {
            float3 candidate;
            float r=closestPolygon(h,i,x,plane.xyz,d,candidate);
            if(r<best) { closest=candidate; best=r; }
        }
        else
        {
            float r=d*sqrt(sq(boxRotate(h.rotation,plane.xyz)*h.scale));
            if(r>depth) { depth=r; normal=plane.xyz; }
        }
    }
    if(best<largest)
    {
        normal=x-closest;
        depth=sqrt(sq(boxRotate(h.rotation,normal)*h.scale));
    }
    if(!isfinite(depth)) { fail(8192); return; }
    if(depth>=h.center.w) return;
    // The vertex query yields an outward normal. The external solve
    // stores the opposite direction with the rigid endpoint first.
    // normalizeSafe rounds the length in shape space. The subsequent
    // getNormalized on the rotated normal uses the reciprocal square root.
    precise float3 dir=boxRotate(h.q,unitVector(unscaled(h,normal)));
    precise float3 world=sq(dir)>0?-dir*rsqrt(sq(dir)):float3(0);
    float mu=friction(h.mat.x,asfloat(pins[1+j/4][j%4]),asuint(h.mat.y));
    precise float pen=(depth-h.mat.z)+mass(state[2*p.n+j].xyz,world);
    writeRow(j,world,pen,mu,float3(1,0,0),asuint(h.mat.y),state[j].xyz+world*depth);
}

groupshared float3 vertices[64],normals[64];
groupshared float projections[64],gaps[64];
groupshared uint2 facets;
groupshared float3 axis;
void selectFaces(Hull h,float3 n,float plane)
{
    float lo=largest,hi=-largest,best=-largest;
    uint choice=none;
    for(uint i=0;i<h.count.x;++i)
    {
        lo=min(lo,projections[i]);
        hi=max(hi,projections[i]);
    }
    if(lo>plane+h.center.w || plane>hi+h.center.w) return;
    for(uint i=0;i<h.count.y;++i)
    {
        if(gaps[i]>h.center.w) return;
        if(gaps[i]>best) { best=gaps[i]; choice=i; }
    }
    if(lo-plane<=best)
    {
        facets.x=choice;
        axis=normals[choice];
        return;
    }
    axis=-n;
    float support=-largest;
    for(uint i=0;i<h.count.y;++i)
    {
        float dotN=inner(normals[i],axis);
        if(dotN>support) { support=dotN; choice=i; }
    }
    float edgeBest=support*support,adjacent=-1;
    uint2 winner=none;
    uint other=none;
    for(uint i=0;i<h.count.z;++i)
    {
        uint2 e=pins[h.edges+i].xy;
        float3 dir=normals[e.x]+normals[e.y];
        float r=inner(dir,axis),denom=sq(dir);
        if(r>0 && r*r>edgeBest*denom) { winner=e; edgeBest=(r*r)/denom; }
        if(any(e==choice) && r*r>adjacent)
        {
            other=e.x==choice?e.y:e.x;
            adjacent=r*r;
        }
    }
    facets=uint2(choice,other);
    if(winner.x!=none)
        facets=inner(normals[winner.x],axis)>inner(normals[winner.y],axis)?winner:winner.yx;
}

// Compact in clip order before reducing. Keep all 4*32 possible inputs
// through duplicate removal, including on devices with small subgroups.
groupshared float4 hit[128];
groupshared uint valid[128],order[128],slots[128];
void reduceContacts(float3 n)
{
    uint count=0;
    for(uint i=0;i<128;++i) if(valid[i]!=0) order[count++]=i;
    if(count>5)
    {
        for(uint j=0;j<count;++j)
        {
            uint i=order[j];
            float4 a=hit[i];
            for(uint k=0;k<count;++k)
            {
                float4 b=hit[order[k]];
                if(sq(a.xyz-b.xyz)<1.e-8f && (b.w<a.w || (a.w==b.w && k>j)))
                    valid[i]=0;
            }
        }
        uint kept=0;
        for(uint j=0;j<count;++j) if(valid[order[j]]!=0) order[kept++]=order[j];
        count=kept;
    }
    if(count>5)
    {
        float3 start=0,axisN=0;
        for(uint step=0;step<5;++step)
        {
            uint pick=none;
            float best=-largest;
            float3 pointPicked=0;
            for(uint j=0;j<count;++j)
            {
                uint i=order[j];
                if(valid[i]!=1) continue;
                float4 cp=hit[i];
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
            if(pick==none) { fail(8192); return; }
            valid[pick]=2;
            if(step==0) start=pointPicked;
            if(step==1) axisN=wedge(n,pointPicked-start);
        }
    }
    if(count==0) return;
    uint ticket;
    InterlockedAdd(pins[0].x,min(count,5u),ticket);
    for(uint j=0;j<count;++j)
    {
        uint i=order[j];
        if(count<=5 || valid[i]==2) slots[i]=ticket++;
    }
}

[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint tid:SV_GroupIndex)
{
    uint pairId=group.x+p.row*group.y;
    if(pairId>=p.tris*p.hulls)
    {
        uint block=pairId-p.tris*p.hulls;
        if(block<1+(p.n*p.hulls-1)/128) vertexContact(block*128+tid);
        return;
    }
    uint j=pairId%p.tris;
    uint4 face=pins[triBase()+j];
    Hull h=loadHull(pairId/p.tris);
    if(filteredTriangle(face.xyz,asuint(h.mat.y))) return;
    float4 inv=conjugateBox(h.q);
    // Preserve the rounding of local vertices before projecting corners.
    // One ULP can change the deepest point on a wide polygon.
    precise float3 offset=boxRotate(inv,-h.center.xyz);
    precise float3 a=localVertex(inv,state[face.x].xyz)+offset;
    precise float3 b=localVertex(inv,state[face.y].xyz)+offset;
    precise float3 c=localVertex(inv,state[face.z].xyz)+offset;
    precise float3 n=wedge(b-a,c-a);
    float mag=sq(n);
    if(!isfinite(mag)) { if(tid==0) fail(8192); return; }
    if(mag==0) return;
    n*=rsqrt(mag);
    if(tid<h.count.x)
    {
        precise float3 vertex=scaled(h,asfloat(pins[h.vertices+tid].xyz));
        vertices[tid]=vertex;
        projections[tid]=inner(vertex,n);
    }
    GroupMemoryBarrierWithGroupSync();
    if(tid<h.count.y)
    {
        float4 plane=asfloat(pins[h.planes+tid]);
        precise float3 dir=unscaled(h,plane.xyz);
        float len2=sq(dir);
        if(!(len2>0) || !isfinite(len2)) fail(8192);
        float r=rsqrt(len2);
        dir*=r;
        normals[tid]=dir;
        float lo=inner(dir,vertices[pins[h.faces+tid].z]);
        float hi=-plane.w*r;
        float x=inner(a,dir),y=inner(b,dir),z=inner(c,dir);
        float mn=min(x,min(y,z)),mx=max(x,max(y,z));
        gaps[tid]=mn>hi+h.center.w || lo>mx+h.center.w?largest:mn-hi;
    }
    GroupMemoryBarrierWithGroupSync();
    if(tid==0)
    {
        facets=none;
        axis=0;
        selectFaces(h,n,inner(n,a));
    }
    GroupMemoryBarrierWithGroupSync();
    if(facets.x==none) return;
    ClipPlane m=frame(axis);
    float3 u=project(m,a),v=project(m,b),w=project(m,c);
    for(uint pass=0;pass<2;++pass)
    {
        uint f=facets[pass];
        if(f==none) break;
        uint2 desc=pins[h.faces+f].xy;
        uint lane=tid%32;
        float3 weights=0,normal=0;
        float sep=0;
        valid[tid]=0;
        slots[tid]=none;
        if(lane<desc.y)
        {
            precise float3 corner=vertices[indexOf(h,desc.x+lane)];
            precise float3 next=vertices[indexOf(h,desc.x+(lane+1)%desc.y)];
            float4 candidate;
            if(clipCorner(a,b,c,n,u,v,w,m,tid/32,corner,next,normals[f],h.center.w,candidate,weights,normal,sep))
            {
                hit[tid]=candidate;
                valid[tid]=1;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if(tid==0) reduceContacts(axis);
        GroupMemoryBarrierWithGroupSync();
        if(slots[tid]!=none)
        {
            precise float3 world=boxRotate(h.q,normal);
            float mu=friction(h.mat.x,asfloat(face.w),asuint(h.mat.y));
            precise float pen=(sep-h.mat.z)+mass(movement(face.xyz,weights),world);
            storeRow(slots[tid],0x80000000u|j,world,pen,mu,weights,asuint(h.mat.y),boxRotate(h.q,hit[tid].xyz)+h.center.xyz,256*pass+tid);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
