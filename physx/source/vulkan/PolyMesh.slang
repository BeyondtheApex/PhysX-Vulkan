// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "MeshShared.slangh"
#include "HeightField.slangh"
#include "BoxTopology.slangh"

// Each group processes one candidate in shape A space. The five output
// slots and their ranks are independent of the device's subgroup size.
static const float largest=3.402823466e+38;
static const uint none=0xffffffffu,triAxis=64,edgeAxis=65;
static const uint boxMin[6]={4,1,0,2,0,0};
groupshared float3 verts[64];
groupshared float4 planes[64];
groupshared float4 choices[32],points[32];
groupshared uint keys[32],bits;
groupshared uint2 sides[32];
groupshared float3 projected[32];

uint vote(bool yes,uint lane)
{
    if(lane==0) bits=0;
    GroupMemoryBarrierWithGroupSync();
    if(yes) InterlockedOr(bits,1u<<lane);
    GroupMemoryBarrierWithGroupSync();
    uint mask=bits;
    GroupMemoryBarrierWithGroupSync();
    return mask;
}
uint winner(float value,uint mask,uint lane)
{
    choices[lane].w=value;
    GroupMemoryBarrierWithGroupSync();
    uint best=firstbitlow(mask);
    for(uint m=mask&(mask-1);m!=0;m&=m-1) {
        uint j=firstbitlow(m);
        if(choices[j].w>choices[best].w) best=j;
    }
    GroupMemoryBarrierWithGroupSync();
    return best;
}
struct Hull {
    uint base,nv,nf,ne,faces;
    uint4 edge(uint i) {
        if(base==none) return uint4(edges[i],boxEnds[i]);
        return geometry[faces+2*nf+i];
    }
    uint3 face(uint i) {
        if(base==none) return uint3(i*4,4,boxMin[i]);
        return geometry[faces+nf+i].xyz;
    }
    float3 pointAt(uint i) {
        uint v;
        if(base==none) v=polygons[i/4][i%4];
        else v=geometry[faces+2*nf+ne+i/4][i%4];
        return verts[v];
    }
};
Hull loadHull(Query q,uint lane)
{
    Hull h;
    h.base=q.hull==none ? none : q.hull-1;
    uint3 counts=uint3(8,6,12);
    if(h.base!=none) counts=geometry[h.base].xyz;
    h.nv=counts.x; h.nf=counts.y; h.ne=counts.z;
    h.faces=h.base+3+h.nv;
    for(uint i=lane;i<h.nv;i+=32) {
        float3 v;
        if(h.base==none) v=corners[i]*q.polyScale;
        else {
            v=asfloat(geometry[h.base+3+i].xyz);
            v=rotate(inv(q.polyQ),rotate(q.polyQ,v)*q.polyScale);
        }
        verts[i]=v;
    }
    for(uint i=lane;i<h.nf;i+=32) {
        float4 n;
        if(h.base==none) n=float4(normals[i],-1);
        else n=asfloat(geometry[h.faces+i]);
        precise float3 rotated=toSurface(q.polyQ,n.xyz)*rcp(q.polyScale);
        n.xyz=rotate(inv(q.polyQ),rotated);
        planes[i]=n*rsqrt(inner(n.xyz,n.xyz));
    }
    GroupMemoryBarrierWithGroupSync();
    return h;
}
struct Triangle {
    float3 v[3];
    float3 n;
    uint3 adj;
    float2 bounds(float3 axis) {
        float x=inner(v[0],axis),y=inner(v[1],axis),z=inner(v[2],axis);
        return float2(min(x,min(y,z)),max(x,max(y,z)));
    }
};
Triangle loadTriangle(Query q,uint tri)
{
    Triangle t;
    uint4 header=geometry[q.base];
    bool field=header.x==fieldTag;
    if(field) {
        fieldTriangle(q,header.z,tri,t.v[0],t.v[1],t.v[2]);
        t.adj=fieldNeighbors(q.base,header.yz,tri);
    } else {
        uint base=q.base+header.w,face=base+header.y+3*tri;
        uint3 indices=geometry[face].xyz;
        // The convex SAT uses original adjacency even when the winding
        // changes. The later feature suppression pass swaps both.
        t.adj=geometry[face+1].xyz;
        if(q.scale.x*q.scale.y*q.scale.z<0) indices=indices.xzy;
        for(uint j=0;j<3;j++) {
            precise float3 v=asfloat(geometry[base+indices[j]].xyz);
            t.v[j]=rotate(inv(q.scaleQ),rotate(q.scaleQ,v)*q.scale.xyz);
        }
    }
    precise float4 r=compose(inv(q.shapeQ),q.meshQ);
    precise float3 offset=rotate(inv(q.shapeQ),q.meshPos.xyz-q.shapePos.xyz);
    precise float3 n=rotate(r,cross3(t.v[1]-t.v[0],t.v[2]-t.v[0]));
    for(uint i=0;i<3;i++) {
        precise float3 transformed=rotate(r,t.v[i])+offset;
        t.v[i]=transformed;
    }
    if(!field) n=cross3(t.v[1]-t.v[0],t.v[2]-t.v[0]);
    float sq=inner(n,n);
    t.n=sq>0 ? n*rsqrt(sq) : float3(0);
    return t;
}

bool separate(Hull h,Triangle t,float margin,uint lane,out float3 axis,out uint feature)
{
    axis=largest; feature=none;
    bool rejected=false;
    float best=-largest;
    uint face=0;
    for(uint i=lane;i<h.nf;i+=32) {
        float4 pl=planes[i];
        float lo=inner(pl.xyz,verts[h.face(i).z]);
        float2 span=t.bounds(pl.xyz);
        rejected|=span.x>margin-pl.w || lo>span.y+margin;
        float gap=span.x+pl.w;
        if(gap>best) { best=gap; face=i; }
    }
    if(vote(rejected,lane)!=0) return false;
    keys[lane]=face;
    uint id=winner(best,0xffffffffu,lane);
    feature=keys[id];
    axis=planes[feature].xyz;
    best=choices[id].w;
    float2 span=float2(largest,-largest);
    for(uint i=lane;i<h.nv;i+=32) {
        float d=inner(verts[i],t.n);
        span=float2(min(span.x,d),max(span.y,d));
    }
    GroupMemoryBarrierWithGroupSync();
    choices[lane].xy=span;
    GroupMemoryBarrierWithGroupSync();
    for(uint j=0;j<32;j++) {
        span.x=min(span.x,choices[j].x);
        span.y=max(span.y,choices[j].y);
    }
    float tri=inner(t.v[0],t.n);
    if(span.x>tri+margin || tri>span.y+margin) return false;
    if(best<span.x-tri) { best=span.x-tri; axis=-t.n; feature=triAxis; }
    float gap=best;
    float3 dir=axis;
    for(uint i=lane;i<3*h.ne;i+=32) {
        uint j=i%3;
        if(t.adj[j]!=none && (t.adj[j]&0x80000000u)!=0) continue;
        uint4 e=h.edge(i/3);
        if(inner(t.n,planes[e.x].xyz)>=0 && inner(t.n,planes[e.y].xyz)>=0) continue;
        float3 n=cross3(verts[e.z]-verts[e.w],t.v[(j+1)%3]-t.v[j]);
        float sq=inner(n,n);
        if(sq<=1e-10) continue;
        n*=rsqrt(sq);
        float2 b=t.bounds(n);
        float lo=largest,hi=-largest;
        for(uint k=0;k<h.nv;k++) {
            float d=inner(verts[k],n);
            lo=min(lo,d); hi=max(hi,d);
        }
        rejected|=lo>b.y+margin || b.x>hi+margin;
        if(gap<b.x-hi) { gap=b.x-hi; dir=n; }
        if(gap<lo-b.y) { gap=lo-b.y; dir=-n; }
    }
    if(vote(rejected,lane)!=0) return false;
    choices[lane].xyz=dir;
    id=winner(gap,0xffffffffu,lane);
    if(choices[id].w>best) { axis=choices[id].xyz; feature=edgeAxis; }
    GroupMemoryBarrierWithGroupSync();
    return true;
}
uint2 selectFaces(Hull h,float3 axis,uint feature,uint lane)
{
    if(feature<triAxis) return uint2(feature,none);
    float best=-largest;
    uint face=0;
    for(uint i=lane;i<h.nf;i+=32) {
        float d=inner(axis,planes[i].xyz);
        if(d>best) { best=d; face=i; }
    }
    keys[lane]=face;
    uint id=winner(best,0xffffffffu,lane);
    face=keys[id];
    best=choices[id].w;
    best*=best;
    float second=-10;
    uint edge=none,neighbor=none;
    GroupMemoryBarrierWithGroupSync();
    for(uint i=lane;i<h.ne;i+=32) {
        uint2 e=h.edge(i).xy;
        float3 n=planes[e.x].xyz+planes[e.y].xyz;
        float dp=inner(n,axis),d=dp*dp,l=inner(n,n);
        if((face==e.x || face==e.y) && d>second) {
            second=d;
            neighbor=face==e.x ? e.y : e.x;
        }
        if(dp>0 && d>best*l) { best=d*rcp(l); edge=i; }
    }
    keys[lane]=edge;
    id=winner(best,0xffffffffu,lane);
    edge=keys[id];
    GroupMemoryBarrierWithGroupSync();
    if(edge!=none) {
        uint2 e=h.edge(edge).xy;
        return inner(planes[e.x].xyz,axis)>inner(planes[e.y].xyz,axis) ? e : e.yx;
    }
    keys[lane]=neighbor;
    id=winner(second,0xffffffffu,lane);
    return uint2(face,keys[id]);
}

void appendPoint(bool active,float3 at,float depth,float margin,uint lane,inout uint count)
{
    uint valid=vote(active && depth<=margin,lane);
    uint dst=count+countbits(valid&((1u<<lane)-1));
    if(dst<32 && (valid&(1u<<lane))!=0) points[dst]=float4(at,depth);
    // Match convexTriangle.cuh addContacts and its NUM_TMP_CONTACTS_PER_PAIR.
    count=min(32u,count+countbits(valid));
}
void clipFace(Hull h,Triangle t,uint face,float3 axis,float margin,uint lane,inout uint count)
{
    float4 pl=planes[face];
    precise float a=inner(pl.xyz,axis),b=inner(t.n,axis);
    if(abs(a)<1e-6 || abs(b)<1e-6) return;
    uint2 span=h.face(face).xy;
    bool live=lane<span.y;
    uint i=live ? lane : 0,next=(i+1)%span.y;
    float3 x=h.pointAt(span.x+i),e=h.pointAt(span.x+next)-x;
    precise float3 m=cross3(e,axis);
    precise float offset=inner(m,x);
    uint2 side=0;
    for(uint j=0;j<3;j++) {
        precise float d=inner(m,t.v[j])-offset;
        side|=uint2(d<0,d>0)<<j;
    }
    if(!live) side=0;
    sides[lane]=side;
    GroupMemoryBarrierWithGroupSync();
    uint excluded=0;
    for(uint k=0;k<span.y;k++) excluded|=sides[k].y;
    float3 y=t.v[lane%3];
    float d=inner(pl.xyz,y)+pl.w;
    float s=d*rcp(a);
    appendPoint(lane<3 && (excluded&(1u<<lane))==0 && d<=margin,mad(-axis,s,y),s,margin,lane,count);
    if(excluded==0) return;
    side|=side<<3;
    uint crossed=((side.x&(side.y>>1))|(side.y&(side.x>>1)))&7;
    uint2 other=0;
    precise float3 cuts[3];
    for(uint j=0;j<3;j++) {
        cuts[j]=cross3(axis,t.v[(j+1)%3]-t.v[j]);
        precise float delta=inner(cuts[j],x)-inner(cuts[j],t.v[j]);
        other|=uint2(delta<0,delta>0)<<j;
    }
    sides[lane]=other;
    float dist=inner(t.n,x)-inner(t.n,t.v[0]);
    appendPoint(live && other.y==0 && dist<=margin,x,-dist*rcp(b),margin,lane,count);
    uint2 adjacent=sides[next];
    crossed&=(other.x&adjacent.y)|(other.y&adjacent.x);
    for(uint j=0;j<3;j++) {
        float denom=inner(cuts[j],e);
        precise float lambda=denom!=0 ? inner(t.v[j]-x,cuts[j])*rcp(denom) : 0;
        precise float3 v=mad(e,lambda,x);
        precise float sep=-inner(v-t.v[j],t.n)*rcp(b);
        appendPoint((crossed&(1u<<j))!=0 && denom!=0,v,sep,margin,lane,count);
    }
}

// Per-triangle reduction differs from the later six-point patch reduction.
// Resolve duplicates before picking four extremes and the deepest remainder.
uint reduceFace(uint count,float3 axis,uint lane)
{
    uint valid=count==32 ? 0xffffffffu : (1u<<count)-1;
    if(count<=5) return valid;
    float4 x=points[lane<count ? lane : 0];
    bool keep=lane<count;
    for(uint j=0;j<count;j++) {
        float4 y=points[j];
        float3 d=x.xyz-y.xyz;
        if(inner(d,d)<1e-8 && (y.w<x.w || (y.w==x.w && j>lane))) keep=false;
    }
    valid=vote(keep,lane);
    if(countbits(valid)<=5) return valid;
    float3 v=mad(-axis,inner(x.xyz,axis),x.xyz);
    projected[lane]=v;
    uint first=winner(x.w,valid,lane);
    uint mask=1u<<first;
    float3 d=v-projected[first];
    uint second=winner(sqrt(inner(d,d)),valid^mask,lane);
    mask|=1u<<second;
    float area=inner(cross3(axis,projected[second]-projected[first]),d);
    mask|=1u<<winner(area,valid^mask,lane);
    mask|=1u<<winner(-area,valid^mask,lane);
    return mask|(1u<<winner(-x.w,valid^mask,lane));
}
uint featureMask(float3 pnt,Triangle t)
{
    float3 a=t.v[0]-pnt,b=t.v[1]-pnt,c=t.v[2]-pnt;
    float3 n=cross3(t.v[1]-t.v[0],t.v[2]-t.v[0]);
    float va=inner(n,cross3(b,c)),vb=inner(n,cross3(c,a)),vc=inner(n,cross3(a,b));
    float total=va+vb+vc;
    float invArea=total==0 ? 0 : rcp(total);
    float v=vb*invArea,w=vc*invArea,u=(1-v)-w;
    if(v>0.97) return 2;
    if(w>0.97) return 3;
    if(u>0.97) return 1;
    if(v+u>0.97) return 4;
    if(u+w>0.97) return 5;
    return w+v>0.97 ? 6 : 0;
}

[numthreads(32,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint id=group.x+group.y*p.rowSize;
    if(id>=scratch[0].y) return;
    uint tri=candidates[2*id].y;
    uint4 meta=candidates[2*id+1];
    Query q=queries[meta.w];
    if(q.hull==0) return;
    Hull h=loadHull(q,lane);
    Triangle t=loadTriangle(q,tri);
    float margin=q.lo.w+q.hi.w;
    float3 axis;
    uint feature,mask=0;
    bool delayed=false;
    if(separate(h,t,margin,lane,axis,feature)) {
        uint2 faces=selectFaces(h,axis,feature,lane);
        uint count=0;
        clipFace(h,t,faces.x,axis,margin,lane,count);
        if(faces.y!=none) clipFace(h,t,faces.y,axis,margin,lane,count);
        GroupMemoryBarrierWithGroupSync();
        mask=reduceFace(count,axis,lane);
        delayed=mask!=0 && feature<triAxis && inner(axis,-t.n)<0.707106781;
    }
    uint bit=1u<<lane;
    if((mask&bit)!=0)
        candidates[4*p.capacity+5*id+countbits(mask&(bit-1))]=asuint(points[lane]);
    if(lane!=0) return;
    float depth=largest;
    for(uint m=mask;m!=0;m&=m-1) depth=min(depth,points[firstbitlow(m)].w);
    uint index=meta.x|(countbits(mask)<<27)|(delayed ? 0x80000000u : 0);
    uint key=tri,code=0;
    if(delayed) code=featureMask(points[0].xyz,t)<<29;
    else if(mask!=0) {
        key|=0x80000000u;
        uint head=bucket(scratch[2+meta.w],tri),prev;
        InterlockedExchange(scratch[head].x,id+1,prev);
        scratch[p.level+id].y=prev;
        scratch[p.level+id].z=key;
    }
    candidates[2*(p.capacity+id)]=asuint(float4(axis,depth));
    candidates[2*(p.capacity+id)+1]=uint4(index,key,code,index);
}
