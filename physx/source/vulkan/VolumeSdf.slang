// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tetrahedron search from sdfCollision.cuh, using the scene's packed fields.
#define PX_VOLUME_TERRAIN
#define PX_VOLUME_SDF
#include "VolumeRigid.slangh"
#include "VolumeTransform.slangh"
#include "SDF.slangh"

// PxTransform::getInverse rotates the translation with rotateInv,
// then applies the conjugate quaternion to each world vertex. Keep
// the two cross products in their respective contraction orders.
float3 inverseVertex(float4 q,float3 world)
{
    float3 v=2.f*world;
    precise float w2=fma(q.w,q.w,-.5f);
    precise float3 term=wedge(v,q.xyz)*q.w;
    precise float3 base=fma(v,w2.xxx,term);
    return fma(q.xyz,inner(q.xyz,v).xxx,base);
}

float3 unit(float3 v)
{
    float length2=sq(v);
    return length2>0?v*rsqrt(length2):float3(0);
}
void projectFace(float3 p0,float3 a,float3 b,float3 c,inout float best,inout float3 result)
{
    float3 q=nearest(p0,a,b,c);
    float d=sq(q-p0);
    if(d<best) { best=d; result=q; }
}
float4 projectWeights(float4 w)
{
    float3 a=float3(1,0,0),b=float3(0,1,0),c=float3(0,0,1),d=0;
    float3 v=w.xyz,pt=nearest(v,a,b,c);
    float best=sq(pt-v);
    projectFace(v,a,c,d,best,pt);
    projectFace(v,a,d,b,best,pt);
    projectFace(v,b,d,c,best,pt);
    precise float last=1.f-pt.x-pt.y-pt.z;
    return float4(pt,last);
}

float span(float3 x,float3 a,float3 b,float3 c,float3 d)
{
    return sqrt(max(max(sq(a-x),sq(b-x)),max(sq(c-x),sq(d-x))));
}

bool query(SdfField field,float3 a,float3 b,float3 c,float3 d,float limit,
           out float3 x,out float3 direction,out float sep)
{
    direction=0;
    sep=0;
    x=(a+b+c+d)*.25f;
    float dist=sdfDistance(field,x);
    float da=sdfDistance(field,a),db=sdfDistance(field,b),dc=sdfDistance(field,c),dd=sdfDistance(field,d);
    float4 w=.25f;
    if(da<db && da<dc && da<dd && da<dist) { x=a; w=float4(1,0,0,0); }
    else if(db<dc && db<dd && db<dist) { x=b; w=float4(0,1,0,0); }
    else if(dc<dd && dc<dist) { x=c; w=float4(0,0,1,0); }
    else if(dd<dist) { x=d; w=float4(0,0,0,1); }

    precise float difference=span(x,a,b,c,d);
    if(!isfinite(difference) || difference==0) { fail(0x800000); return false; }
    float step=inverseLength(2.f*difference);
    [loop] for(uint i=0;i<16;++i)
    {
        float3 g=sdfRaw(field,x,false).xyz;
        precise float magnitude=sqrt(sq(g));
        g=magnitude>0?g*inverseLength(magnitude):float3(.571846586f,.705545099f,.418566116f);
        float4 slope=float4(inner(g,a-x),inner(g,b-x),inner(g,c-x),inner(g,d-x));
        float4 next=fma(-step.xxxx,slope,w);
        step*=.8f;
        if(any(next<=-.0001f) || any(next>=1.0001f)) next=projectWeights(next);
        precise float3 base=b*next.y;
        precise float3 point=fma(d,next.www,fma(c,next.zzz,fma(a,next.xxx,base)));
        x=point;
        float4 delta=w-next;
        if(fma(delta.w,delta.w,sq(delta.xyz))<1.e-3f*1.e-3f) break;
        w=next;
    }
    float3 clampPoint=clamp(x,field.lower,field.upper);
    float3 diff=x-clampPoint;
    dist=sdfSample(field,(clampPoint-field.lower)*field.invDx);
    if(dist>=limit) return false;
    direction=unit(fma(unit(sdfRaw(field,x,false).xyz),abs(dist).xxx,diff));
    sep=dist+inner(direction,diff);
    return sep<limit;
}

[numthreads(64,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    uint i=index.x+index.y*p.row;
    if(i>=p.count) return;
    uint face=p.begin+i;
    Tetra t;
    if(!loadRigidTet(face,t)) return;
    if(p.stage<18 || p.hull>=p.stage-1) { fail(0x800000); return; }
    uint offset=atlas[p.hull+1];
    if(offset==0 || offset>p.stage-17) { fail(0x800000); return; }
    SdfField field=sdfLoad(offset);
    float3 v[4];
    float3 shift=rotateCore(p.rotation,-2.f*p.originDistance.xyz,true);
    [unroll] for(uint j=0;j<4;++j)
    {
        float3 world=t.v[j];
        v[j]=inverseVertex(p.rotation,world)+shift;
    }
    float3 center=(v[0]+v[1]+v[2]+v[3])*.25f;
    float3 scale=p.extents,inv=1.f/scale;
    // Bound the inverse transform by its largest singular value. The
    // signs are still needed for point and inverse-transpose normal maps.
    float least=min(abs(scale.x),min(abs(scale.y),abs(scale.z)));
    float radius=span(center,v[0],v[1],v[2],v[3])/least;
    float limit=p.originDistance.w/least;
    if(sdfDistance(field,scaleCore(center,inv))>=radius+limit) return;
    float3 x,dir;
    float sep;
    if(!query(field,scaleCore(v[0],inv),scaleCore(v[1],inv),scaleCore(v[2],inv),
                    scaleCore(v[3],inv),limit,x,dir,sep)) return;
    dir=scaleCore(dir,inv);
    float length2=sq(dir);
    if(length2>0)
    {
        float mult=rsqrt(length2);
        sep*=mult;
        dir*=mult;
    }
    if(!isfinite(sep) || !all(isfinite(dir)) || !all(isfinite(x))) { fail(0x800000); return; }
    if(sep>=p.originDistance.w) return;
    rawContact(face,worldCore(x),-rotateCore(p.rotation,2.f*dir,false),sep);
}
