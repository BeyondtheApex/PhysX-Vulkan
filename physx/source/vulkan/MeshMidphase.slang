// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "MeshShared.slangh"
#include "HeightField.slangh"
#include "MeshPlane.slangh"

// The node arity is fixed by the SDK. All 32 invocations synchronize
// through workgroup memory, including on devices with narrower waves.
groupshared uint2 partial[32];
groupshared uint2 pending[320];
groupshared uint bits;

uint2 accumulate(uint2 a,uint2 b)
{
    uint lo=a.x+b.x;
    return uint2(lo,a.y+b.y+uint(lo<a.x));
}
void scan(uint job,uint lane)
{
    uint i=32*job+lane;
    uint2 v=0;
    if(i<p.entries) v=scratch[p.level+i].xy;
    partial[lane]=v;
    GroupMemoryBarrierWithGroupSync();
    for(uint step=1;step<32;step*=2) {
        if(lane>=step) v=accumulate(v,partial[lane-step]);
        GroupMemoryBarrierWithGroupSync();
        partial[lane]=v;
        GroupMemoryBarrierWithGroupSync();
    }
    if(i<p.entries) scratch[p.level+i].z=lane!=0 ? partial[(lane+31)%32].x : 0;
    if(lane==31) {
        if(p.parent!=0) scratch[p.parent+job]=uint4(v,0,0);
        else {
            uint error=scratch[0].x;
            if(v.y!=0 || v.x>p.capacity) error|=4;
            scratch[0]=uint4(error,v,0);
            uint jobs=error==0 ? (v.x+127)/128 : 0;
            scratch[1]=uint4(min(jobs,65535u),(jobs+65534)/65535,1,0);
        }
    }
}
float3 world(Query q,float3 v)
{
    v=rotate(inv(q.scaleQ),rotate(q.scaleQ,v)*q.scale.xyz);
    return rotate(q.meshQ,v)+q.meshPos.xyz;
}
bool unit(float4 q) { return all(isfinite(q)) && abs(dot(q,q)-1)<0.02; }
bool valid(Query q)
{
    return q.base<p.records && (q.cacheSlot==0 || p.entries>=q.cacheSlot) && all(isfinite(q.lo)) && all(isfinite(q.hi)) &&
           all(q.lo.xyz<=q.hi.xyz) && min(q.lo.w,q.hi.w)>=0 &&
           unit(q.shapeQ) && unit(q.meshQ) && unit(q.scaleQ) &&
           all(isfinite(q.scale.xyz)) && all(q.scale.xyz!=0) &&
           all(isfinite(q.shapePos.xyz)) && all(isfinite(q.localCenter.xyz)) && all(isfinite(q.meshPos.xyz));
}

// Akenine-Moller triangle/box SAT. Preserve the choice of edge
// endpoints in GuIntersectionTriangleBoxRef for grazing contacts.
bool edgeTest(float3 edge,float3 a,float3 b,float3 c,float3 d,float3 extent)
{
    float3 x=cross3(a,edge),y=cross3(b,edge);
    x.z=cross3(c,edge).z;
    y.z=cross3(d,edge).z;
    float3 f=abs(edge);
    float3 r=mad(f.zxy,extent.yzx,f.yzx*extent.zxy);
    return all(min(x,y)<=r) && all(max(x,y)>=-r);
}
bool triangleBox(float3 a,float3 b,float3 c,float3 extent)
{
    if(any(min(min(a,b),c)>extent) || any(max(max(a,b),c)<-extent)) return false;
    if(all(abs(a)<=extent) || all(abs(b)<=extent) || all(abs(c)<=extent)) return true;
    float3 u=b-a,v=c-b,w=a-c;
    if(!edgeTest(u,a,c,b,c,extent) || !edgeTest(v,a,c,a,b,extent) ||
       !edgeTest(w,a,b,b,c,extent)) return false;
    float3 n=cross3(u,v);
    return abs(inner(n,a))<=inner(abs(n),extent);
}
uint vote(bool active,uint lane)
{
    if(lane==0) bits=0;
    GroupMemoryBarrierWithGroupSync();
    if(active) InterlockedOr(bits,1u<<lane);
    GroupMemoryBarrierWithGroupSync();
    uint result=bits;
    GroupMemoryBarrierWithGroupSync();
    return result;
}
void fail(uint error,uint lane)
{
    if(lane==0) InterlockedOr(scratch[0].x,error);
}
void traverseField(Query q,uint4 h,uint job,uint lane,bool emit)
{
    uint2 size=h.yz;
    uint words=h.w;
    if(any(q.scale.xyz<=0)) { fail(1,lane); return; }
    if(any(size<2) || words>(1u<<29)) { fail(2,lane); return; }
    if(words/size.x!=size.y || words%size.x!=0 || (words+3)/4>p.records-q.base-1) {
        fail(2,lane);
        return;
    }
    if(p.entries!=0) {
        if(scratch[2+job].w!=0) return;
    }
    // Transform the world AABB, then inflate in heightfield local space.
    float3 extent=(q.hi.xyz-q.lo.xyz)*0.5;
    float4 rotation=inv(q.meshQ);
    float3 center=rotate(rotation,(q.hi.xyz+q.lo.xyz)*0.5)+rotate(rotation,-q.meshPos.xyz);
    float3 radius=abs(rotate(rotation,float3(extent.x,0,0)))+
                  abs(rotate(rotation,float3(0,extent.y,0)))+
                  abs(rotate(rotation,float3(0,0,extent.z)));
    float margin=q.lo.w+q.hi.w;
    float3 lo=((center-radius)-margin)*rcp(q.scale.xyz);
    float3 hi=((center+radius)+margin)*rcp(q.scale.xyz);
    if(!all(isfinite(lo)) || !all(isfinite(hi))) { fail(1,lane); return; }
    if(any(lo.xz>float2(size-1)) || any(hi.xz<0)) return;
    uint2 first=min(uint2(max(floor(lo.xz),float2(0))),size-2);
    uint2 end=min(uint2(min(ceil(hi.xz),float2(size))),size-1);
    if(any(end<=first)) return;
    uint2 span=end-first;
    uint total=2*span.x*span.y;
    uint start=0,found=0;
    if(emit) start=scratch[2+job].z;
    for(uint block=0;block<total;block+=32) {
        uint i=block+lane;
        uint tri=0,material=127;
        bool hit=false;
        if(i<total) {
            uint row=first.x+(i/2)/span.y,col=first.y+(i/2)%span.y;
            uint cell=row*size.y+col;
            tri=2*cell+(i&1);
            material=(fieldWord(q.base,cell)>>(16+8*(i&1)))&127;
            float4 heights=float4(fieldHeight(q.base,cell),fieldHeight(q.base,cell+1),
                                  fieldHeight(q.base,cell+size.y),fieldHeight(q.base,cell+size.y+1));
            hit=material!=127 && any(heights<=hi.y) && any(heights>=lo.y);
        }
        uint mask=vote(hit,lane);
        if(emit && hit) {
            uint rank=found+countbits(mask&((1u<<lane)-1));
            uint outId=2*(start+rank);
            if(p.layoutMode!=0) scratch[p.parent+start+rank]=0;
            candidates[outId]=uint4(q.manager,tri,rank,q.meshShape);
            candidates[outId+1]=uint4(tri,material,tri,job);
        }
        found+=countbits(mask);
    }
    if(!emit && lane==0) scratch[2+job]=uint4(found,0,0,0);
}
void traverse(uint job,uint lane)
{
    bool emit=p.stage==3;
    // During the count pass the error word is an atomic destination.
    // Read it only after the dispatch barrier that precedes emission.
    if(emit) {
        if(p.layoutMode==3 && job==0 && lane==0) {
            uint n=scratch[0].x==0 ? scratch[0].y : 0;
            scratch[p.parent-1]=uint4(min(n,65535u),(n+65534)/65535,1,0);
        }
        if(scratch[0].x!=0) return;
    }
    Query q=queries[job];
    if(!emit && p.entries==0 && lane==0) scratch[2+job]=0;
    if(!valid(q) || (p.layoutMode!=0 && ((!isPlane(q) && !(q.shapePos.w>0)) || !isfinite(q.shapePos.w) ||
       !isfinite(q.meshPos.w) || q.meshPos.w<0 || (q.meshPos.w!=0 && p.layoutMode<2)))) {
        fail(1,lane); return;
    }
    if(isPlane(q)) {
        if(p.layoutMode<2 || q.meshPos.w!=0 || geometry[q.base].x==fieldTag) { fail(1,lane); return; }
    } else if(q.hull!=0) {
        if(p.layoutMode!=3 || q.meshPos.w!=0 || !all(isfinite(q.polyScale)) ||
           any(q.polyScale<=0) || !unit(q.polyQ)) { fail(1,lane); return; }
        if(q.hull!=0xffffffffu) {
            uint base=q.hull-1;
            if(base>=p.records) { fail(2,lane); return; }
            uint4 dims=geometry[base];
            if(any(dims.xy<4) || any(dims.xy>64) || dims.z!=dims.x+dims.y-2 ||
               dims.w!=2*dims.z || 3+dims.x+2*dims.y+dims.z+(dims.w+3)/4>p.records-base) {
                fail(2,lane); return;
            }
        }
    }
    uint4 h=geometry[q.base];
    if(h.x==fieldTag) { traverseField(q,h,job,lane,emit); return; }
    uint left=p.records-q.base;
    if(any(h.xyz==0) || h.x>=h.w || h.w>=left || h.y>left-h.w || h.z>(left-h.w-h.y)/3) {
        fail(2,lane); return;
    }
    if(p.layoutMode!=0 && (3*h.z+3)/4>left-h.w-h.y-3*h.z) { fail(2,lane); return; }
    if(p.entries!=0) {
        if(scratch[2+job].w!=0) return;
    }
    if(isPlane(q)) {
        if(emit) planeContacts(q,job,lane,q.base+h.w,h.y);
        return;
    }
    uint start=0;
    if(emit) start=scratch[2+job].z;
    float margin=q.lo.w+q.hi.w;
    float3 center=(q.hi.xyz+q.lo.xyz)*0.5,extent=(q.hi.xyz-q.lo.xyz)*0.5+margin;
    float4 meshInv=inv(q.meshQ);
    float3 local=rotate(meshInv,q.shapePos.xyz-q.meshPos.xyz);
    float3 com=vertexSpace(q,local+rotate(relativeRotation(q),q.localCenter.xyz));
    float3 mid=vertexSpace(q,rotate(meshInv,center-q.meshPos.xyz));
    float3 radius=abs(vertexSpace(q,rotate(meshInv,float3(extent.x,0,0))))+
                  abs(vertexSpace(q,rotate(meshInv,float3(0,extent.y,0))))+
                  abs(vertexSpace(q,rotate(meshInv,float3(0,0,extent.z))));
    if(!all(isfinite(com)) || !all(isfinite(mid)) || !all(isfinite(radius))) {
        fail(1,lane); return;
    }
    uint verts=q.base+h.w,faces=verts+h.y;
    uint depth=0,current=0,found=0,visited=0;
    while(true) {
        if((current&1)==0) {
            uint node=current>>1;
            if(node>=h.x || ++visited>h.x) { fail(2,lane); return; }
            uint2 row=geometry[q.base+1+node].xy;
            if(row.x<=h.x || row.x>=h.w || row.y==0 || row.y>32 || row.y*2>h.w-row.x) {
                fail(2,lane); return;
            }
            uint index=q.base+row.x;
            bool overlap=false;
            if(lane<row.y) {
                float3 lo=asfloat(geometry[index+2*lane].xyz),hi=asfloat(geometry[index+2*lane+1].xyz);
                overlap=all(lo<=mid+radius) && all(hi>=mid-radius);
            }
            uint mask=vote(overlap,lane);
            if(mask!=0) {
                if(depth==320) { fail(2,lane); return; }
                if(lane==0) pending[depth]=uint2(index,mask);
                depth++;
            }
        } else {
            uint first=current>>7,n=(current>>1)&63;
            if(n==0 || n>32 || first>=h.z || n>h.z-first) { fail(2,lane); return; }
            uint t=first+lane;
            bool hit=false;
            uint4 tri=0;
            if(lane<n) {
                tri=geometry[faces+3*t];
                if(any(tri.xyz>=h.y) || tri.w>=h.z) {
                    if(!emit) InterlockedOr(scratch[0].x,2u);
                } else {
                    float3 a=asfloat(geometry[verts+tri.x].xyz);
                    float3 b=asfloat(geometry[verts+tri.y].xyz);
                    float3 c=asfloat(geometry[verts+tri.z].xyz);
                    float3 normal=cross3(b-a,c-a);
                    float length2=inner(normal,normal);
                    if(length2>0) {
                        normal*=rsqrt(length2);
                        if(inner(normal,com)>=inner(normal,a))
                            hit=triangleBox(world(q,a)-center,world(q,b)-center,world(q,c)-center,extent);
                    }
                }
            }
            uint mask=vote(hit,lane);
            uint count=countbits(mask);
            if(count>h.z-found) { fail(2,lane); return; }
            if(hit && emit) {
                uint rank=found+countbits(mask&((1u<<lane)-1));
                if(p.layoutMode!=0) scratch[p.parent+start+rank]=0;
                uint outId=2*(start+rank);
                uint2 info=geometry[faces+3*t+2].xy;
                candidates[outId]=uint4(q.manager,t,rank,q.meshShape);
                candidates[outId+1]=uint4(tri.w,info,job);
            }
            found+=count;
        }
        if(depth==0) break;
        // Visit children in descending slot order, equivalent to pushing
        // matching lanes in increasing order and popping a LIFO. One mask
        // per level replaces the flat pending-node stack.
        GroupMemoryBarrierWithGroupSync();
        uint2 top=pending[depth-1];
        uint slot=firstbithigh(top.y);
        current=geometry[top.x+2*slot].w;
        top.y^=1u<<slot;
        GroupMemoryBarrierWithGroupSync();
        if(top.y==0) depth--;
        else if(lane==0) pending[depth-1]=top;
    }
    if(!emit && lane==0) scratch[2+job]=uint4(found,0,0,0);
}
[numthreads(32,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint job=group.x+group.y*p.rowSize;
    if(p.stage==0 || p.stage==3) {
        if(job<p.pairs) traverse(job,lane);
    } else if(32*job<p.entries) {
        if(p.stage==1) scan(job,lane);
        else if(32*job+lane<p.entries) scratch[p.level+32*job+lane].z+=scratch[p.parent+job].z;
    }
}
