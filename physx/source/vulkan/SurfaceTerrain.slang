// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// femClothPrimitives.cu, femClothClothMidPhase.cu and triangletriangle.cuh
#define PX_SURFACE_TERRAIN
#include "SurfaceClip.slangh"
#define PX_PARTICLE_MESH
#include "HeightField.slangh"
#include "SurfaceWitness.slangh"
struct QueryData
{
    float4 origin,q,scaleQ,material;
    float3 scale;
    uint base,id;
    uint4 face;
    Tri cloth;
};
float3 toVertex(QueryData t,float3 x)
{
    float3 local=boxRotate(conjugateBox(t.q),x-t.origin.xyz);
    return boxRotate(conjugateBox(t.scaleQ),boxRotate(t.scaleQ,local)/t.scale);
}
float3 toWorld(QueryData t,float3 x)
{
    float3 v=boxRotate(conjugateBox(t.scaleQ),boxRotate(t.scaleQ,x)*t.scale);
    return boxRotate(t.q,v)+t.origin.xyz;
}
float3 normalized(float3 v)
{
    float len=sq(v);
    return len>0?v*rsqrt(len):float3(0);
}
float3 edge(Tri t,uint k) { return k==0?t.b-t.a:(k==1?t.c-t.a:t.c-t.b); }
float3 projection(Tri t,float3 n)
{
    return float3(inner(n,t.a),inner(n,t.b),inner(n,t.c));
}
float lowest(float3 v) { return min(v.x,min(v.y,v.z)); }
float separation(Tri a,Tri b,float4 planeA,float4 planeB,float limit)
{
    float best=max(lowest(projection(a,planeB.xyz))+planeB.w,lowest(projection(b,planeA.xyz))+planeA.w);
    [loop] for(uint k=0;k<9 && best<limit;++k)
    {
        float3 axis=wedge(edge(a,k/3),edge(b,k%3));
        float mag=sq(axis);
        if(mag>1.e-5f)
        {
            axis*=rsqrt(mag);
            float3 x=projection(a,axis),y=projection(b,axis);
            best=max(best,max(lowest(y)-highest(x),lowest(x)-highest(y)));
        }
    }
    return best;
}

// Preserve vertex order across each cut. A convex loop can grow by
// at most one vertex per plane, from three vertices to at most eight.
uint cut(inout float3 poly[8],uint count,float3 base,float3 n)
{
    if(count<3) return count;
    float3 tmp[8];
    float d=inner(n,base);
    uint size=0;
    float da=inner(n,poly[0])-d;
    for(uint i=0;i<count;++i)
    {
        float3 a=poly[i],b=poly[(i+1)%count];
        float db=inner(n,b)-d;
        if(da<=0)
        {
            if(size>=8) { fail(8192); return 0; }
            tmp[size++]=a;
        }
        if((da>0)!=(db>0))
        {
            if(size>=8) { fail(8192); return 0; }
            float f=abs(da)/(abs(da)+abs(db));
            tmp[size++]=fma(a,(1.f-f).xxx,b*f);
        }
        da=db;
    }
    for(uint i=0;i<size;++i) poly[i]=tmp[i];
    return size;
}
void collide(QueryData t,Tri r)
{
    float3 raw=wedge(r.b-r.a,r.c-r.a);
    // Normalize the face with separately rounded length and reciprocal.
    // The edge planes use the reciprocal square root of their squared length.
    precise float mag=sqrt(sq(raw));
    float3 normal=mag>0?raw*inverseLength(mag):float3(0);
    if(!all(isfinite(normal))) { fail(8192); return; }
    if(sq(normal)==0) return;
    float reach=t.origin.w;
    float3 poly[8];
    poly[0]=t.cloth.a; poly[1]=t.cloth.b; poly[2]=t.cloth.c;
    uint count=3;
    [loop] for(uint i=0;i<5 && count>=3;++i)
    {
        float3 a=i==0?r.a:(i==1?r.b:r.c);
        float3 b=i==0?r.b:(i==1?r.c:r.a);
        float3 n=i<3?normalized(wedge(b-a,normal)):(i==3?normal:-normal);
        count=cut(poly,count,i<3?a:fma(n,reach.xxx,r.a),n);
    }
    if(count==0) return;
    float d=inner(normal,r.a),tolerance=.01f*reach;
    float closest=3.402823466e38f;
    float3 pointSum=0;
    uint hits=0;
    for(uint i=0;i<count;++i)
    {
        float sep=inner(normal,poly[i])-d;
        if(sep<closest-tolerance) { closest=sep; pointSum=poly[i]; hits=1; }
        else if(sep<closest+tolerance) { pointSum+=poly[i]; ++hits; }
    }
    if(closest>=reach) return;
    precise float3 location=pointSum*(1.f/float(hits));
    float3 weights=terrainWeights(t.cloth,location);
    float3 world=-normal;
    float mu=friction(t.material.x,asfloat(t.face.w),asuint(t.material.y));
    precise float pen=(closest-t.material.z)+mass(movement(t.face.xyz,weights),world);
    // A large heightfield can expose more than 2^32 potential pairs.
    // Stop reserving at capacity, including after previous geometry passes.
    uint ticket;
    InterlockedAdd(pins[0].x,0,ticket);
    for(;;)
    {
        if(ticket>=p.slots) { fail(0x4000u); return; }
        uint old;
        InterlockedCompareExchange(pins[0].x,ticket,ticket+1,old);
        if(old==ticket) break;
        ticket=old;
    }
    storeRow(ticket,0x80000000u|t.id,world,pen,mu,weights,asuint(t.material.y),location);
}
float4 facePlane(float3 a,float3 b,float3 c)
{
    float3 n=wedge(b-a,c-a);
    float len=sq(n);
    n=len>0?n*rsqrt(len):float3(0);
    return float4(n,-inner(a,n));
}
struct RankedFaces { float4 score; uint4 lane,triangle; };
void selectFace(inout RankedFaces top,uint lane,uint triangle,float score)
{
    [unroll] for(uint i=0;i<4;++i)
    {
        if(top.lane[i]==lane)
        {
            if(score>=top.score[i]) return;
            top.score[i]=score;
            top.triangle[i]=triangle;
            return;
        }
        if(score<top.score[i] || (score==top.score[i] && lane<top.lane[i]))
        {
            float oldScore=top.score[i];
            uint oldLane=top.lane[i],oldTriangle=top.triangle[i];
            top.score[i]=score;
            top.lane[i]=lane;
            top.triangle[i]=triangle;
            // Drop the old entry if this lane was improved and moved up.
            [unroll] for(uint k=i+1;k<4;++k)
            {
                uint prev=top.lane[k];
                float dist=top.score[k];
                uint id=top.triangle[k];
                top.lane[k]=oldLane;
                top.score[k]=oldScore;
                top.triangle[k]=oldTriangle;
                if(prev==lane) break;
                oldLane=prev;
                oldScore=dist;
                oldTriangle=id;
            }
            return;
        }
    }
}


void meshScan(QueryData t,uint4 h)
{
    uint base=t.base,left=p.records-base;
    if(any(h.xyz==0) || h.x>=h.w || h.w>=left || h.y>left-h.w || h.z>(left-h.w-h.y)/3)
    { fail(8192); return; }
    uint verts=base+h.w,faces=verts+h.y;
    Tri local;
    local.a=toVertex(t,t.cloth.a);
    local.b=toVertex(t,t.cloth.b);
    local.c=toVertex(t,t.cloth.c);
    float limit=t.origin.w;
    float3 lo=min(local.a,min(local.b,local.c))-limit;
    float3 hi=max(local.a,max(local.b,local.c))+limit;
    if(!all(isfinite(lo)) || !all(isfinite(hi))) { fail(8192); return; }
    float4 clothPlane=facePlane(local.a,local.b,local.c);
    float3 center=(local.a+local.b+local.c)*(1.f/3.f);
    RankedFaces top;
    top.score=limit;
    top.lane=32;
    top.triangle=0;
    uint node=0,slot=33,visits=1;
    [loop] for(;;)
    {
        uint4 row=geometry[base+1+node];
        if(row.x<=h.x || row.x>=h.w || row.y==0 || row.y>32 || row.y*2>h.w-row.x)
        { fail(8192); return; }
        if(slot==33) slot=row.y;
        if(slot==0)
        {
            if(node==0) break;
            if(row.z>=node || row.w==0 || row.w>32) { fail(8192); return; }
            node=row.z;
            slot=row.w-1;
            continue;
        }
        if(slot>row.y) { fail(8192); return; }
        uint index=base+row.x+2*(--slot);
        uint4 lower=geometry[index];
        if(any(asfloat(lower.xyz)>hi) || any(asfloat(geometry[index+1].xyz)<lo)) continue;
        uint code=lower.w;
        if((code&1)==0)
        {
            uint child=code>>1;
            if(child<=node || child>=h.x || ++visits>h.x ||
               any(geometry[base+1+child].zw!=uint2(node,slot+1))) { fail(8192); return; }
            node=child;
            slot=33;
            continue;
        }
        uint first=code>>7,num=(code>>1)&63;
        if(num==0 || num>32 || first>=h.z || num>h.z-first) { fail(8192); return; }
        [loop] for(uint j=0;j<num;++j)
        {
            uint3 ids=geometry[faces+3*(first+j)].xyz;
            if(any(ids>=h.y)) { fail(8192); return; }
            float3 x=asfloat(geometry[verts+ids.x].xyz);
            float3 y=asfloat(geometry[verts+ids.y].xyz);
            float3 z=asfloat(geometry[verts+ids.z].xyz);
            float4 plane=facePlane(x,y,z);
            if(inner(plane.xyz,center)+plane.w<0) continue;
            Tri other;
            other.a=x; other.b=y; other.c=z;
            float sep=separation(local,other,clothPlane,plane,limit);
            if(sep<limit) selectFace(top,j,first+j,sep);
        }
    }
    [loop] for(uint k=0;k<4;++k)
    {
        if(top.lane[k]==32) break;
        uint3 ids=geometry[faces+3*top.triangle[k]].xyz;
        // Mesh-space culling already uses the source winding. Restore it
        // after reflection so clipping uses the same outward normal.
        if(t.scale.x*t.scale.y*t.scale.z<0) ids=ids.xzy;
        Tri tri;
        tri.a=toWorld(t,asfloat(geometry[verts+ids.x].xyz));
        tri.b=toWorld(t,asfloat(geometry[verts+ids.y].xyz));
        tri.c=toWorld(t,asfloat(geometry[verts+ids.z].xyz));
        collide(t,tri);
    }
}

float3 fieldPoint(QueryData t,uint cols,uint v)
{
    float3 x=float3(float(v/cols),fieldHeight(t.base,v),float(v%cols))*t.scale;
    return boxRotate(t.q,x)+t.origin.xyz;
}
void fieldScan(QueryData t,uint4 h)
{
    uint2 size=h.yz;
    if(any(size<2) || h.w>0x20000000 || h.w/size.y!=size.x ||
       h.w!=size.x*size.y || (h.w+3)/4>p.records-t.base-1) { fail(8192); return; }
    float4 q=conjugateBox(t.q);
    float3 a=boxRotate(q,t.cloth.a-t.origin.xyz);
    float3 b=boxRotate(q,t.cloth.b-t.origin.xyz);
    float3 c=boxRotate(q,t.cloth.c-t.origin.xyz);
    float3 lo=(min(a,min(b,c))-t.origin.w)/t.scale;
    float3 hi=(max(a,max(b,c))+t.origin.w)/t.scale;
    float3 lower=min(lo,hi),upper=max(lo,hi);
    if(!all(isfinite(lower)) || !all(isfinite(upper))) { fail(8192); return; }
    if(any(lower.xz>float2(size-1)) || any(upper.xz<0.f)) return;
    uint2 start=min(uint2(max(floor(lower.xz),float2(0))),size-2);
    uint2 end=min(uint2(min(ceil(upper.xz),float2(size))),size-1);
    for(uint r=start.x;r<end.x;++r)
    for(uint j=start.y;j<end.y;++j)
    {
        uint cell=r*size.y+j;
        float4 y=float4(fieldHeight(t.base,cell),fieldHeight(t.base,cell+1),
                        fieldHeight(t.base,cell+size.y),fieldHeight(t.base,cell+size.y+1));
        if(all(y>upper.y) || all(y<lower.y)) continue;
        uint bits=fieldWord(t.base,cell);
        [loop] for(uint i=0;i<2;++i)
        {
            if(((bits>>(16+8*i))&127)==127) continue;
            uint3 ids=fieldIndices(t.base,size.y,2*cell+i);
            if(t.scale.x*t.scale.z<0) ids=ids.xzy;
            Tri tri;
            tri.a=fieldPoint(t,size.y,ids.x);
            tri.b=fieldPoint(t,size.y,ids.y);
            tri.c=fieldPoint(t,size.y,ids.z);
            collide(t,tri);
        }
    }
}
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint index=tid.x+tid.y*p.row;
    // Padded lanes of the final dispatch row may wrap at UINT32_MAX.
    if(index<tid.x || index>=p.tris*(p.terrain-p.fields)) return;
    QueryData t;
    t.id=index%p.tris;
    t.face=pins[triBase()+t.id];
    if(filtered(t.face.x) && filtered(t.face.y) && filtered(t.face.z)) return;
    t.cloth.a=state[t.face.x].xyz;
    t.cloth.b=state[t.face.y].xyz;
    t.cloth.c=state[t.face.z].xyz;
    uint at=terrainBase()+5*(index/p.tris);
    t.origin=asfloat(pins[at]);
    t.q=asfloat(pins[at+1]);
    t.material=asfloat(pins[at+2]);
    t.scale=asfloat(pins[at+3].xyz);
    t.base=pins[at+3].w;
    t.scaleQ=asfloat(pins[at+4]);
    if(t.base>=p.records) { fail(8192); return; }
    uint4 h=geometry[t.base];
    if(h.x==fieldTag) fieldScan(t,h);
    else meshScan(t,h);
}
