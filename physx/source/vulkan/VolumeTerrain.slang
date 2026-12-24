// SPDX-License-Identifier: Apache-2.0
#define PX_VOLUME_TERRAIN
#include "VolumeRigid.slangh"
float3 orderedCross(float3 a,float3 b) { return wedge(a,b); }
#include "SDFGjk.slangh"
#include "VolumeTransform.slangh"
#define PX_PARTICLE_MESH
#include "HeightField.slangh"

struct Triangle { float3 a,b,c; };
struct Core { Tetra body; Triangle tri; };
float coreRadius(Core core) { return 1.e-6f; }
float3 corePoint(Core core,uint i) { return core.body.v[i]; }
// The CUDA mesh path places the tetrahedron first in the Minkowski
// difference. Keep the first witness on the tetrahedron even at ties.
// Preserve the two support reductions separately. On a coplanar edge
// rounding the other product first can move the witness to its far end.
float meshDot(float3 a,float3 b) { return fma(a.z,b.z,fma(a.y,b.y,a.x*b.x)); }
float3 terrainDifference(Core core,Tetra t,float3 d,bool epa,out uint id)
{
    float dist=inner(d,t.v[0]);
    id=0;
    [unroll] for(uint i=1;i<4;++i)
    {
        float v=inner(d,t.v[i]);
        if(v>dist) { id=i; dist=v; }
    }
    Triangle tri=core.tri;
    float da=epa?meshDot(d,tri.a):inner(d,tri.a);
    float db=epa?meshDot(d,tri.b):inner(d,tri.b);
    float dc=epa?meshDot(d,tri.c):inner(d,tri.c);
    float3 other=dc<min(da,db)?tri.c:(db<da?tri.b:tri.a);
    return t.v[id]-other;
}
float3 difference(Core core,Tetra t,float3 d,out uint id) { return terrainDifference(core,t,d,true,id); }
#include "VolumeCore.slangh"

float3 toLocal(float3 world)
{
    return rotateCore(p.rotation,2.f*(world-p.originDistance.xyz),true);
}
float3 worldField(uint cols,uint v)
{
    float3 point=float3(float(v/cols),fieldHeight(p.hull,v),float(v%cols))*p.extents;
    return rotateCore(p.rotation,2.f*point,false)+p.originDistance.xyz;
}

void collide(uint face,Tetra t,Triangle tri,bool field)
{
    Core core;
    core.body=t;
    core.tri=tri;
    float3 n=wedge(tri.c-tri.a,tri.b-tri.a);
    float length2=sq(n);
    if(length2==0) return;
    n*=rsqrt(length2);
    float3 dir,x;
    float3 delta;
    precise float3 center=(tri.a+tri.b+tri.c)*(1.f/3.f);
    if(!queryCore(core,t,center,p.originDistance.w,dir,x,delta)) return;
    if(!field && inner(dir,n)<0.f) return;
    precise float3 normal=field?n:dir*rsqrt(sq(dir));
    float sep=projection(delta,normal);
    if(!all(isfinite(normal)) || sq(normal)==0 || !isfinite(sep)) { fail(0x800000); return; }
    uint ticket;
    InterlockedAdd(contacts[0].x,1,ticket);
    if(ticket>=p.slots) { fail(0x1000000); return; }
    // The mapping pass reuses the regular solver bindings. Raw contacts
    // have a tag above the inactive and active states (0 and 1).
    uint at=1+4*ticket;
    contacts[at]=uint4(face,2+p.mode,asuint(p.friction),asuint(p.bias));
    contacts[at+1]=asuint(float4(x,p.rest));
    contacts[at+2]=asuint(float4(normal,sep));
}

void fieldScan(uint face,Tetra t,uint4 h,float3 lo,float3 hi)
{
    uint2 size=h.yz;
    if(any(size<2) || h.w>0x20000000 || h.w/size.y!=size.x ||
       h.w!=size.x*size.y || (h.w+3)/4>p.stage-p.hull-1) { fail(0x800000); return; }
    float3 a=lo/p.extents,b=hi/p.extents;
    lo=min(a,b);
    hi=max(a,b);
    if(any(lo.xz>float2(size-1)) || any(hi.xz<0.f)) return;
    uint2 start=min(uint2(max(floor(lo.xz),float2(0))),size-2);
    uint2 end=min(uint2(min(ceil(hi.xz),float2(size))),size-1);
    for(uint r=start.x;r<end.x;++r)
    for(uint c=start.y;c<end.y;++c)
    {
        uint cell=r*size.y+c;
        float4 y=float4(fieldHeight(p.hull,cell),fieldHeight(p.hull,cell+1),
                        fieldHeight(p.hull,cell+size.y),fieldHeight(p.hull,cell+size.y+1));
        if(all(y>hi.y) || all(y<lo.y)) continue;
        uint bits=fieldWord(p.hull,cell);
        [loop] for(uint i=0;i<2;++i)
        {
            if(((bits>>(16+8*i))&127)==127) continue;
            uint3 tri=fieldIndices(p.hull,size.y,2*cell+i);
            if(p.extents.x*p.extents.z<0) tri=tri.xzy;
            Triangle core;
            core.a=worldField(size.y,tri.x);
            core.b=worldField(size.y,tri.y);
            core.c=worldField(size.y,tri.z);
            collide(face,t,core,true);
        }
    }
}

// Match the original tetrahedron/mesh midphase in vertex space.
// One winner per BV32 leaf offset, then the best four offsets across
// the entire tree. Keep only the four current minima in registers.
// A discarded offset can reenter only with a strictly better score.
float4 facePlane(float3 a,float3 b,float3 c)
{
    float3 n=wedge(b-a,c-a);
    float len=sq(n);
    n=len>0?n*rsqrt(len):float3(0);
    return float4(n,-inner(a,n));
}
float4 boundPlane(float3 a,float3 b,float3 c,float3 d)
{
    float4 plane=facePlane(a,b,c);
    return inner(plane.xyz,d)+plane.w>0?-plane:plane;
}
float projectFace(float4 plane,float3 a,float3 b,float3 c)
{
    return min(inner(plane.xyz,a)+plane.w,min(inner(plane.xyz,b)+plane.w,inner(plane.xyz,c)+plane.w));
}
struct Selection { float4 score; uint4 lane,triangle; };
void selectFace(inout Selection top,uint lane,uint triangle,float score)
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

// The scene cache stores BV32 parent links and sibling continuations.
// Bound each tetrahedron in vertex space, then visit intersecting leaves
// without a per-thread depth limit or a bounded intermediate pair list.
void meshScan(uint face,Tetra t,uint4 h)
{
    uint base=p.hull,left=p.stage-base;
    if(any(h.xyz==0) || h.x>=h.w || h.w>=left || h.y>left-h.w || h.z>(left-h.w-h.y)/3)
    { fail(0x800000); return; }
    uint verts=base+h.w,faces=verts+h.y;
    float3 inv=1.f/p.extents;
    float3 a=scaleCore(toLocal(t.v[0]),inv);
    float3 b=scaleCore(toLocal(t.v[1]),inv);
    float3 c=scaleCore(toLocal(t.v[2]),inv);
    float3 d=scaleCore(toLocal(t.v[3]),inv);
    if(inner(b-a,wedge(c-a,d-a))<=1.e-9f) return;
    float3 lo=min(min(a,b),min(c,d)),hi=max(max(a,b),max(c,d));
    float3 scale=abs(p.extents);
    float limit=p.originDistance.w/min(scale.x,min(scale.y,scale.z));
    if(!all(isfinite(lo)) || !all(isfinite(hi)) || !isfinite(limit)) { fail(0x800000); return; }
    float4 p0=boundPlane(a,b,c,d),p1=boundPlane(a,b,d,c),p2=boundPlane(a,c,d,b),p3=boundPlane(b,c,d,a);
    // Gu::constructTetrahedron uses the first face centroid for culling.
    float3 center=(a+b+c)*(1.f/3.f);
    Selection top;
    top.score=limit;
    top.lane=32;
    top.triangle=0;
    uint node=0,slot=33,visits=1;
    [loop] for(;;)
    {
        uint4 row=geometry[base+1+node];
        if(row.x<=h.x || row.x>=h.w || row.y==0 || row.y>32 || row.y*2>h.w-row.x)
        { fail(0x800000); return; }
        if(slot==33) slot=row.y;
        if(slot==0)
        {
            if(node==0) break;
            if(row.z>=node || row.w==0 || row.w>32) { fail(0x800000); return; }
            node=row.z;
            slot=row.w-1;
            continue;
        }
        if(slot>row.y) { fail(0x800000); return; }
        uint index=base+row.x+2*(--slot);
        uint4 lower=geometry[index];
        float3 gap=max(max(asfloat(lower.xyz)-hi,lo-asfloat(geometry[index+1].xyz)),float3(0));
        if(sq(gap)>=limit*limit) continue;
        uint code=lower.w;
        if((code&1)==0)
        {
            uint child=code>>1;
            if(child<=node || child>=h.x || ++visits>h.x ||
               any(geometry[base+1+child].zw!=uint2(node,slot+1))) { fail(0x800000); return; }
            node=child;
            slot=33;
            continue;
        }
        uint first=code>>7,num=(code>>1)&63;
        if(num==0 || num>32 || first>=h.z || num>h.z-first) { fail(0x800000); return; }
        [loop] for(uint j=0;j<num;++j)
        {
            uint3 ids=geometry[faces+3*(first+j)].xyz;
            if(any(ids>=h.y)) { fail(0x800000); return; }
            float3 x=asfloat(geometry[verts+ids.x].xyz);
            float3 y=asfloat(geometry[verts+ids.y].xyz);
            float3 z=asfloat(geometry[verts+ids.z].xyz);
            float4 plane=facePlane(x,y,z);
            if(inner(plane.xyz,center)+plane.w<0) continue;
            float sep=projectFace(plane,x,y,z);
            sep=max(sep,projectFace(p0,x,y,z));
            sep=max(sep,projectFace(p1,x,y,z));
            sep=max(sep,projectFace(p2,x,y,z));
            sep=max(sep,projectFace(p3,x,y,z));
            if(sep<limit) selectFace(top,j,first+j,sep);
        }
    }
    [loop] for(uint k=0;k<4;++k)
    {
        if(top.lane[k]==32) break;
        uint3 ids=geometry[faces+3*top.triangle[k]].xyz;
        Triangle tri;
        tri.a=worldCore(asfloat(geometry[verts+ids.x].xyz));
        tri.b=worldCore(asfloat(geometry[verts+ids.y].xyz));
        tri.c=worldCore(asfloat(geometry[verts+ids.z].xyz));
        collide(face,t,tri,false);
    }
}

[numthreads(64,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    uint i=index.x+index.y*p.row;
    if(i>=p.count) return;
    uint face=p.begin+i;
    Tetra t;
    if(!loadRigidTet(face,t)) return;
    float3 lo=min(min(t.v[0],t.v[1]),min(t.v[2],t.v[3]));
    float3 hi=max(max(t.v[0],t.v[1]),max(t.v[2],t.v[3]));
    float3 c=toLocal((hi+lo)*.5f),e=(hi-lo)*.5f+p.originDistance.w;
    float3 extent=abs(rotateCore(p.rotation,float3(2*e.x,0,0),true))+
                  abs(rotateCore(p.rotation,float3(0,2*e.y,0),true))+
                  abs(rotateCore(p.rotation,float3(0,0,2*e.z),true));
    if(p.hull>=p.stage || !all(isfinite(c)) || !all(isfinite(extent))) { fail(0x800000); return; }
    uint4 h=geometry[p.hull];
    if(h.x==fieldTag) fieldScan(face,t,h,c-extent,c+extent);
    else meshScan(face,t,h);
}
