// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Vulkan implementation of PhysX's sphere bucket, including plane/capsule
// and capsule/capsule. A manager owns its patch and both point slots, so
// changes of touch state never depend on a global allocation order.
struct Params {
    uint pairs,shapes,materials,transforms,rowSize,stage,bodyCapacity,remapOffset,previousPairs,pointLimit;
    uint pcmPairs,oldPcmPairs,pcmScratch;
    float lengthScale;
    uint hullBase,hullRecords,hullPairs,hullJobs,polyPairs,averagePoint,corePairs,coreJobs;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> data;
[[vk::binding(1,0)]] StructuredBuffer<float4> poses;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> output;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;

struct Shape {
    float3 size;
    uint type,material;
    uint2 mesh;
    float4 q;
    float3 pos;
    float distance;
};
float3 rotate(float4 q,float3 v);
float4 multiply(float4 a,float4 b);
Shape loadShape(uint id,uint transformId)
{
    Shape s;
    uint base=p.pairs+2*id;
    s.size=asfloat(data[base].xyz);
    s.type=data[base].w;
    s.material=data[base+1].x;
    s.mesh=data[base+1].yz;
    float4 t;
    if(p.bodyCapacity==0) {
        s.q=poses[transformId*2];
        t=poses[transformId*2+1];
    } else {
        uint k=p.pairs+2*(p.shapes+p.materials)+transformId*3;
        s.q=asfloat(data[k]);
        t=asfloat(data[k+1]);
        uint node=data[k+2].x;
        if(node<p.bodyCapacity) {
            float4 q=poses[node*14+7];
            s.q=multiply(q,s.q);
            t.xyz=rotate(q,t.xyz)+poses[node*14+8].xyz;
        } else if(node!=0xffffffffu) s.q=0; // rejected by pose validation
    }
    s.pos=t.xyz;
    s.distance=t.w;
    return s;
}
uint materialBase(uint id) { return p.pairs+2*(p.shapes+id); }
// Reject malformed hulls before any persistent contacts are replaced.
bool validHull(Shape s)
{
    if(s.mesh.x>=p.hullRecords || s.mesh.y>=p.hullRecords || any(s.size<=0) || !all(isfinite(s.size))) return false;
    float4 q=asfloat(data[p.hullBase+s.mesh.y]);
    if(!all(isfinite(q)) || abs(dot(q,q)-1)>0.02) return false;
    uint base=p.hullBase+s.mesh.x;
    uint4 h=data[base];
    if(any(h.xy<4) || any(h.xy>64) || h.z!=h.x+h.y-2 || h.w!=2*h.z) return false;
    if(3+h.x+2*h.y+h.z+(h.w+3)/4>p.hullRecords-s.mesh.x) return false;
    float4 ext=asfloat(data[base+1]);
    if(!all(isfinite(ext)) || any(ext<=0) || !all(isfinite(asfloat(data[base+2])))) return false;
    uint spans=base+3+h.x+h.y;
    for(uint i=0;i<h.x;i++) if(!all(isfinite(asfloat(data[base+3+i])))) return false;
    uint total=0;
    for(uint i=0;i<h.y;i++) {
        float4 plane=asfloat(data[base+3+h.x+i]);
        if(!all(isfinite(plane)) || abs(dot(plane.xyz,plane.xyz)-1)>0.02) return false;
        uint4 face=data[spans+i];
        if(face.y<3 || face.y>32 || face.x>h.w || face.y>h.w-face.x || face.z>=h.x) return false;
        total+=face.y;
    }
    if(total!=h.w) return false;
    for(uint i=0;i<h.z;i++) {
        uint4 edge=data[spans+h.y+i];
        if(any(edge.xy>=h.y) || any(edge.zw>=h.x) || edge.x==edge.y || edge.z==edge.w) return false;
    }
    for(uint i=0;i<h.w;i++) if(data[spans+h.y+h.z+i/4][i%4]>=h.x) return false;
    return true;
}
uint validate(Shape s)
{
    if(s.material>=p.materials || s.material>65535) return 1;
    if(s.type==4 && (s.mesh.x>5 || !all(isfinite(s.size)) || any(s.size<0) ||
                     !isfinite(asfloat(s.mesh.y)) || asfloat(s.mesh.y)<0)) return 4;
    if(s.type==5 && !validHull(s)) return 64;
    if(!all(isfinite(s.q)) || abs(dot(s.q,s.q)-1)>0.02 || !all(isfinite(s.pos)) ||
       !isfinite(s.distance) || s.distance<0 ||
       (s.type==0 && (!(s.size.x>0) || !isfinite(s.size.x))) ||
       (s.type==2 && (s.size.x<0 || s.size.y<=0 || !all(isfinite(s.size.xy)))) ||
       (s.type==3 && (any(s.size<=0) || !all(isfinite(s.size))))) return 4;
    uint m=materialBase(s.material);
    if(!all(isfinite(asfloat(data[m]))) || any(data[m+1].yzw>3) || data[m+1].x>255) return 8;
    return 0;
}
#include "Material.slangh"
float4 material(uint i,uint j,out uint flags)
{
    uint a=materialBase(i),b=materialBase(j);
    return combineMaterials(asfloat(data[a]),asfloat(data[b]),data[a+1],data[b+1],flags);
}
float inner(float3 a,float3 b) { return mad(a.z,b.z,mad(a.x,b.x,a.y*b.y)); }
float sq(float3 v) { return inner(v,v); }
float3 axis(float4 q)
{
    float x=q.x*2,w=q.w*2;
    return float3(mad(q.x,x,mad(q.w,w,-1.0)),mad(q.y,x,q.z*w),mad(q.z,x,-q.y*w));
}
float3 rotate(float4 q,float3 v)
{
    float3 d=v*2;
    return mad(q.xyz,inner(q.xyz,d),mad(d,mad(q.w,q.w,-0.5),cross(q.xyz,d)*q.w));
}
float4 conjugate(float4 q) { return float4(-q.xyz,q.w); }
float4 multiply(float4 a,float4 b)
{
    return float4(a.w*b.xyz+b.w*a.xyz+cross(a.xyz,b.xyz),a.w*b.w-inner(a.xyz,b.xyz));
}
struct Patch { float4 first,second; float3 normal; uint count; };
void addPoint(inout Patch h,float3 n,float3 pos,float separation)
{
    float4 v=float4(pos,separation);
    if(h.count==0) h.first=v;
    else h.second=v;
    h.normal=n;
    ++h.count;
}
#include "ConvexCorePlane.slangh"
#ifdef CORE_NPHASE
#include "ConvexCoreContacts.slangh"
#endif
void sphere(inout Patch h,Shape a,Shape b,float margin)
{
    float r=a.size.x;
    float3 delta=a.pos-b.pos;
    if(b.type==0) {
        float rr=r+b.size.x,m=rr+margin,d2=sq(delta);
        if(m*m>d2) {
            // CUDA divides by the rounded distance. Do not fold 1/sqrt
            // into rsqrt, which can move a world-space point by an ULP.
            precise float d=sqrt(d2);
            precise float inv=1.0/max(d,1e-4);
            float3 n=d<=1e-4 ? float3(1,0,0) : delta*inv;
            addPoint(h,n,mad(n,b.size.x,b.pos),d-rr);
        }
    } else if(b.type==1) {
        float sep=rotate(conjugate(b.q),delta).x-r;
        float3 n=axis(b.q);
        if(sep<=margin) addPoint(h,n,mad(-n,r,a.pos),sep);
    } else if(b.type==2) {
        float3 arm=axis(b.q)*b.size.x;
        float3 start=b.pos+arm,span=(b.pos-arm)-start,offset=a.pos-start;
        float denom=sq(span);
        float u=denom>0 ? saturate(inner(offset,span)/denom) : 0.0;
        float d2=sq(mad(-span,u,offset)),rr=r+b.size.y,m=rr+margin;
        if(m*m>d2) {
            float3 v=a.pos-mad(span,u,start);
            float d=sqrt(sq(v));
            float3 n=d>1.192092896e-7 ? v*(1.0/d) : float3(1,0,0);
            addPoint(h,n,mad(-n,r,a.pos),sqrt(d2)-rr);
        }
    } else {
        float3 x=rotate(conjugate(b.q),delta);
        float3 closest=clamp(x,-b.size,b.size),v=x-closest;
        float d2=sq(v),m=r+margin;
        if(m*m<=d2) return;
        if(all(abs(x)<=b.size)) {
            float3 slack=b.size-abs(x);
            uint k=slack.x<=min(slack.y,slack.z) ? 0 : (slack.y<=slack.z ? 1 : 2);
            float3 local=0;
            local[k]=x[k]>=0 ? 1 : -1;
            float3 n=rotate(b.q,local);
            addPoint(h,n,mad(n,slack[k],a.pos),-slack[k]-r);
        } else {
            // Keep the rounded reciprocal as an FP32 intermediate. Folding
            // 1/rsqrt(d2) to sqrt(d2) changes the separation before PGS bias.
            precise float inv=max(rsqrt(d2),1.17549435e-38);
            addPoint(h,rotate(b.q,v*inv),rotate(b.q,closest)+b.pos,1.0/inv-r);
        }
    }
}
void planeCapsule(inout Patch h,Shape a,Shape b,float margin)
{
    float4 inv=conjugate(a.q);
    float3 center=rotate(inv,b.pos-a.pos);
    float3 arm=axis(multiply(inv,b.q))*b.size.x;
    float3 n=normalize(axis(a.q));
    for(int i=0;i<2;++i) {
        float3 v=i==0 ? center+arm : center-arm;
        if(v.x<=b.size.y+margin) addPoint(h,-n,mad(-n,b.size.y,rotate(a.q,v)+a.pos),v.x-b.size.y);
    }
}
void capsules(inout Patch h,Shape a,Shape b,float margin)
{
    float3 shift=(a.pos+b.pos)*0.5;
    float3 x=a.pos-shift,y=b.pos-shift;
    float3 ax=axis(a.q)*a.size.x,ay=axis(b.q)*b.size.x;
    float3 s=x+ax,t=y+ay,ex=x-ax,ey=y-ay;
    float3 u=ex-s,v=ey-t,w=s-t;
    float uu=sq(u),vv=sq(v),uv=inner(u,v),uw=inner(u,w),vw=inner(v,w);
    const float eps=1e-6;
    float determinant=mad(uu,vv,-uv*uv);
    float guess=determinant<eps ? 0.5 : saturate(mad(uv,vw,-uw*vv)/determinant);
    float j=vv>eps ? saturate(mad(uv,guess,vw)*(1.0/vv)) : 0;
    float i=uu>eps ? saturate(mad(uv,j,-uw)*(1.0/uu)) : 0;
    float3 ca=mad(u,i,s),cb=mad(v,j,t),delta=ca-cb;
    float d2=sq(delta),r=a.size.y+b.size.y,m=r+margin;
    if(d2<eps) {
        float3 n=normalize(rotate(conjugate(a.q),float3(0,1,0)));
        addPoint(h,n,mad(-n,a.size.y,ca)+shift,-a.size.y);
        return;
    }
    if(m*m<d2) return;
    if(uu>=eps && vv>=eps && abs(inner(u*(1.0/sqrt(uu)),v*(1.0/sqrt(vv))))>0.9998) {
        // Preserve CUDA's ordered endpoint projection and last candidate normal.
        for(uint k=0;k<4 && h.count<2;++k) {
            bool onA=k<2;
            float3 point=k==0 ? t : (k==1 ? ey : (k==2 ? s : ex));
            float3 origin=onA ? s : t,span=onA ? u : v;
            float frac=inner(point-origin,span)/(onA ? uu : vv);
            if(frac<0 || frac>1) continue;
            float3 proj=mad(span,frac,origin);
            float3 pa=onA ? proj : point,diff=onA ? proj-point : point-proj;
            float len=sqrt(sq(diff));
            float3 n=diff*(1.0/len);
            addPoint(h,n,mad(-n,a.size.y,pa)+shift,len-r);
        }
    }
    if(h.count==0) {
        float3 n=normalize(delta);
        addPoint(h,n,mad(-n,a.size.y,ca)+shift,sqrt(d2)-r);
    }
}

#ifdef BOX_NPHASE
#include "BoxContacts.slangh"
#endif
#if defined(BOX_PCM_NPHASE) || defined(HULL_PCM_NPHASE) || defined(POLY_NPHASE)
// finishContactsKernel computes its average over the first N manifold
// lanes, where N is the number passing the separation test. Keep the
// original lanes until after the XOR-2, XOR-1 reduction. The added point
// participates in solving and reports but never enters the PCM history.
void finishConvex(inout Patch h,uint id,Shape solid,float4 localB[4],uint count,float radius,float limit)
{
    float4 points[4];
    uint keep=0;
    for(uint i=0;i<count;i++) {
        float sep=localB[i].w-radius;
        points[i]=float4(rotate(solid.q,localB[i].xyz)+solid.pos,sep);
        if(sep<=limit) keep|=1u<<i;
    }
    uint valid=countbits(keep);
    if(p.averagePoint!=0 && valid>1) {
        precise float4 even=points[0]+(valid>2 ? points[2] : float4(0));
        precise float4 odd=points[1]+(valid>3 ? points[3] : float4(0));
        precise float4 sum=even+odd;
        h.first=sum*rcp(float(valid));
        h.count=1;
    }
    for(uint mask=keep;mask!=0;mask&=mask-1) {
        float4 pt=points[firstbitlow(mask)];
        uint j=h.count++;
        if(j==0) h.first=pt;
        else if(j==1) h.second=pt;
        else output[6*p.pairs+4*id+j-2]=asuint(pt);
    }
}
#include "BoxPlaneContacts.slangh"
#ifdef POLY_NPHASE
#include "PolyContacts.slangh"
groupshared uint polyError;
#else
#include "RoundedContacts.slangh"
#endif
#endif

#if defined(HULL_PCM_NPHASE) || defined(POLY_NPHASE)
[numthreads(64,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint job=group.x+p.rowSize*group.y;
#ifdef POLY_NPHASE
    uint counter=p.hullJobs+1,start=p.hullPairs-p.polyPairs;
    // A malformed polygon in another group can also set an error
    // during clipping. Make the early exit uniform across this group.
    if(lane==0) {
        uint code;
        InterlockedOr(status[0],0u,code);
        polyError=code;
    }
    GroupMemoryBarrierWithGroupSync();
    if(polyError!=0 || job>=status[counter]) return;
#else
    uint counter=p.hullJobs,start=0;
    if(status[0]!=0 || job>=status[counter]) return;
#endif
    uint id=status[p.hullJobs+2+start+job];
#else
[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint id=tid.x+p.rowSize*tid.y;
#ifdef CORE_NPHASE
    if(id>=p.corePairs) return;
    uint invalid;
    InterlockedOr(status[0],0u,invalid);
    if(invalid!=0) return;
    if(status[p.coreJobs]!=p.corePairs) {
        InterlockedOr(status[0],2u);
        return;
    }
    id=status[p.coreJobs+1+id];
#endif
#endif
    if(id>=p.pairs) return;
    uint4 pair=data[id];
    if(p.stage==0 && (any(pair.xy>=p.shapes) || any(pair.zw>=p.transforms))) {
        InterlockedOr(status[0],1u);
        return;
    }
#if !defined(CORE_NPHASE) && !defined(POLY_NPHASE)
    if(p.stage!=0) {
        if(status[0]!=0) return;
    }
#endif
    Shape a=loadShape(pair.x,pair.z),b=loadShape(pair.y,pair.w);
    if(p.stage==0) {
        uint lo=min(a.type,b.type),hi=max(a.type,b.type);
        uint error=validate(a)|validate(b);
        uint previous=id;
        // Gather before any slot is overwritten, including cycles and
        // refreshed managers that move from the old table to the new tail.
        if(p.remapOffset!=0) {
            uint4 v=data[p.remapOffset+id/2];
            uint2 entry=(id&1)==0 ? v.xy : v.zw;
            previous=entry.x;
            if(entry.x==0xffffffffu) {
                if((entry.y&0xff0000ffu)!=0 || ((entry.y>>16)&3)==3) error|=16;
                status[1+id]=entry.y;
            } else if(entry.x>=p.previousPairs || entry.y!=0) error|=16;
            else {
                uint mask=1u<<(entry.x%32),oldMask;
                InterlockedOr(status[1+p.pairs+entry.x/32],mask,oldMask);
                if((oldMask&mask)!=0) error|=16;
                status[1+id]=output[6*entry.x+5].x;
            }
        }
        if(error!=0) { InterlockedOr(status[0],error); return; }
        if(((hi==3 && (lo==1 || lo==2)) || (hi==5 && lo!=4)) && p.pcmPairs!=0) {
            if(hi==5) {
                if(p.hullPairs==0) error|=64;
                else {
                    uint jobIndex;
                    uint kind=uint(lo>=3),split=p.hullPairs-p.polyPairs;
                    InterlockedAdd(status[p.hullJobs+kind],1,jobIndex);
                    if(jobIndex>=(kind!=0 ? p.polyPairs : split)) error|=64;
                    else status[p.hullJobs+2+kind*split+jobIndex]=id;
                }
            }
            uint slot;
            InterlockedAdd(status[p.pcmScratch],1,slot);
            if(slot>=p.pcmPairs) error|=32;
            else {
                status[p.pcmScratch+1+id]=slot;
                if(previous!=0xffffffffu && p.oldPcmPairs!=0) {
                    uint oldSlot=output[6*previous+5].w;
                    if(oldSlot>p.oldPcmPairs) error|=32;
                    else if(oldSlot!=0) {
                        uint src=10*(p.remapOffset!=0 ? p.previousPairs : p.pairs)+12*(oldSlot-1);
                        uint dst=p.pcmScratch+1+p.pairs+48*slot;
                        for(uint i=0;i<12;i++) {
                            uint4 v=output[src+i];
                            for(uint j=0;j<4;j++) status[dst+4*i+j]=v[j];
                        }
                    }
                }
            }
        } else if((lo==4 || hi==4) && lo!=1 && hi<=5) {
            if(p.corePairs==0 || p.pointLimit!=6) error|=2;
            else {
                uint jobIndex;
                InterlockedAdd(status[p.coreJobs],1u,jobIndex);
                if(jobIndex>=p.corePairs) error|=2;
                else status[p.coreJobs+1+jobIndex]=id;
            }
        } else if(!((lo==0 && hi<=3) || (lo>=1 && hi==2) ||
                    (((lo==3 && hi==3) || (hi==4 && lo==1)) && p.pointLimit==6))) error|=2;
        if(error!=0) InterlockedOr(status[0],error);
        return;
    }
    Patch h=(Patch)0;
    bool flip=a.type>b.type;
    bool boxPair=a.type==3 && b.type==3;
    bool meshPair=max(a.type,b.type)==5;
    bool planePair=min(a.type,b.type)==1 && (max(a.type,b.type)==3 || meshPair);
    bool capsuleBox=min(a.type,b.type)==2 && max(a.type,b.type)==3;
    uint cache=0;
#ifdef CORE_NPHASE
    if((a.type!=4 && b.type!=4) || a.type==1 || b.type==1) return;
    // The SDK evaluates this bucket in contact manager order.
    flip=false;
    convexCoreContacts(h,a,b,id);
#elif defined(POLY_NPHASE)
    cache=1+status[p.pcmScratch+1+id];
    polyContacts(h,flip ? b : a,flip ? a : b,id,cache-1,lane);
    if(lane!=0) return;
#elif defined(HULL_PCM_NPHASE)
    cache=1+status[p.pcmScratch+1+id];
    if(planePair) planeContacts(h,flip ? b : a,flip ? a : b,id,cache-1,lane);
    else roundedContacts(h,flip ? b : a,flip ? a : b,id,cache-1,lane);
    if(lane!=0) return;
#elif defined(BOX_PCM_NPHASE)
    if((!planePair || meshPair) && !capsuleBox) return;
    cache=1+status[p.pcmScratch+1+id];
    if(capsuleBox) roundedContacts(h,flip ? b : a,flip ? a : b,id,cache-1,0);
    else planeContacts(h,flip ? b : a,flip ? a : b,id,cache-1,0);
#elif defined(BOX_NPHASE)
    if(!boxPair) return;
    boxContacts(h,a,b,id);
#else
    if(boxPair || planePair || capsuleBox || meshPair ||
       ((a.type==4 || b.type==4) && a.type!=1 && b.type!=1)) return;
    Shape x=flip ? b : a,y=flip ? a : b;
    float margin=x.distance+y.distance;
    if(x.type==0) sphere(h,x,y,margin);
    else if(x.type==1 && y.type==4) corePlaneContacts(h,x,y,id,margin);
    else if(x.type==1) planeCapsule(h,x,y,margin);
    else capsules(h,x,y,margin);
#endif
    uint base=6*id;
    uint old;
    if(p.remapOffset!=0) old=status[1+id];
    else old=output[base+5].x;
    uint prev=(old>>8)&255,flags=(old>>16)&255;
    bool hit=h.count!=0;
    uint next=(flags&~3u)|(hit ? 2u : 1u);
    uint changed=uint(((flags&2)!=0)!=hit || (flags&3)==0);
    output[base+5]=uint4((prev<<24)|(next<<16)|(uint(hit)<<8),changed,uint(prev!=uint(hit)),cache);
    output[base]=asuint(h.first);
    output[base+1]=asuint(h.second);
    float4 mat=0;
    uint combined=0;
    // The convex-plane patch always stores plane material first.
    if((planePair || (a.type==4 && b.type==1)) && flip) {
        uint tmp=a.material; a.material=b.material; b.material=tmp;
    }
    if(hit) mat=material(a.material,b.material,combined);
    output[base+2]=asuint(float4(flip && hit ? -h.normal : h.normal,mat.z));
    output[base+3]=asuint(float4(mat.xy,mat.w,0));
    output[base+4]=uint4(hit ? a.material : 0,hit ? b.material : 0,combined,h.count);
}
