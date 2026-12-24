// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define PX_PARTICLE_SDF 1
#include "ParticlePrimitives.slang"
#include "SDF.slangh"

// The extrapolated CUDA separation rounds X before fusing Y and Z.
float fieldProjection(float3 a,float3 b)
{
    precise float x=a.x*b.x;
    return fma(a.z,b.z,fma(a.y,b.y,x));
}
float3 fieldUnit(float3 v)
{
    float m=lengthSq(v);
    return m>0.f?v*rsqrt(m):float3(0);
}
float4 fieldVertex(SdfField field,float3 v,float tolerance)
{
    float3 edge=clamp(v,field.lower,field.upper);
    float3 diff=v-edge;
    float dist=sdfSample(field,(edge-field.lower)*field.invDx);
    if(dist>=tolerance) return float4(0,0,0,3.402823466e+38f);
    float3 gradient=sdfRaw(field,v,false).xyz;
    if(lengthSq(gradient)==0.f) gradient=float3(.5448762f,.672269f,.398825f);
    // Match doVertexSDFCollision and PxSdfSampleWithGrad, including
    // re-normalization and extrapolation outside the support.
    // PxVec3::normalize rounds the length first, getNormalized uses
    // a reciprocal square root. Prevent contraction across the first
    // division. Every nonzero FP32 squared length has sqrt > 1e-30.
    precise float m=lengthSq(gradient);
    precise float mag=sqrt(m);
    gradient=gradient*(1.f/max(mag,1.e-30f));
    float3 dir=fieldUnit(fma(fieldUnit(gradient),abs(dist).xxx,diff));
    return float4(dir,dist+inner(dir,diff));
}

bool fieldContact(SdfField field,Shape s,float4 q,float3 start,float3 predicted,out float4 hit)
{
    hit=0;
    float3 invScale=1.f/s.dimensions.xyz;
    float3 scale=abs(s.dimensions.xyz);
    float contact=p.contact+s.center.w,rest=p.rest+s.dimensions.w;
    float tolerance=contact/min(scale.x,min(scale.y,scale.z));
    float3 shift=rotatePoint(s.rotation,-s.center.xyz,true);
    float3 pos=rotatePoint(s.rotation,predicted,true)+shift;
    float3 prev=rotatePoint(s.rotation,start,true)+shift;
    float3 current=scaledDirection(pos,q,invScale);
    if(!all(isfinite(current)) || !isfinite(tolerance)) { fail(INVALID); return false; }
    if(sdfDistance(field,current)>=tolerance) return false;
    float4 initial=0;
    float factor=1.f;
    float3 samplePoint=scaledDirection(prev,q,invScale),pt=0;
    [loop] for(uint phase=0;phase<3;++phase)
    {
        if(!all(isfinite(samplePoint))) { fail(INVALID); return false; }
        float4 v=fieldVertex(field,samplePoint,tolerance);
        v.xyz=scaledDirection(v.xyz,q,invScale);
        if(phase==0) { initial=v; samplePoint=current; continue; }
        if(phase==1)
        {
            if(v.w>=tolerance && initial.w>=tolerance) return false;
            // The predicted normal determines the correction for both samples.
            float m=lengthSq(v.xyz);
            if(m>0.f) factor=rsqrt(m);
            v*=factor;
            initial*=factor;
            if(initial.w<contact) { hit=float4(initial.xyz,initial.w-rest); return true; }
            if(v.w>0.f && v.w<contact)
            {
                hit=float4(v.xyz,(v.w-rest)+inner(v.xyz,prev-pos));
                return true;
            }
            if(p.scale==0.f || v.w>=0.f) return false;
            // Subtract the two rounded local positions before normalization.
            precise float3 motion=pos-prev;
            float3 d=fieldUnit(motion);
            float denom=inner(v.xyz,d);
            if(denom==0.f || !isfinite(initial.w)) return false;
            pt=fma(d,(-max(0.f,initial.w-rest)/denom).xxx,prev);
            if(!all(isfinite(pt))) return false;
            // psMeshMidphaseCollision applies the inverse pose again
            // at the extrapolated CCD point. Preserve its coordinate convention.
            samplePoint=scaledDirection(rotatePoint(s.rotation,pt,true)+shift,q,invScale);
        }
        else
        {
            v*=factor;
            if(v.w>=contact) return false;
            hit=float4(v.xyz,(v.w-rest)+fieldProjection(v.xyz,prev-pt));
            return true;
        }
    }
    return false;
}

[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint i=128*(group.x+p.width*group.y)+lane;
    if(i>=p.live || dst[2]!=0) return;
    bool write=p.stage==10;
    uint temp=fieldScratch(i);
    uint first=0,expected=0,oneWay=0;
    if(write)
    {
        expected=dst[temp]&0x0fffffffu;
        if(expected==0) return;
        uint interval=dst[temp+1];
        first=interval&0x0fffffffu;
        oneWay=interval>>28;
        uint end=dst[5+i];
        if(first<dst[4+i] || first>end || end>p.limit || expected>end-first || oneWay>12)
        { fail(INVALID); return; }
    }
    float3 prev=readPosition(2*p.n+i),pos=readPosition(i);
    uint count=0;
    for(uint h=0;h<p.fields;++h)
    {
        uint base=instanceBase(p.hulls+p.meshes+h);
        uint4 info=packet[base+1];
        if(info.x>=p.count || info.y>=p.slots) { fail(INVALID); return; }
        Shape s=readShape(info.x);
        uint k=atlas[1+info.y];
        if(s.id.x!=SDF_MESH || s.id.w!=h || k<=p.slots || k>p.atlasWords-17)
        { fail(INVALID); return; }
        bool fixedBody=s.id.z==0xffffffffu;
        if(!fixedBody && p.diffuse!=0) continue;
        float4 hit;
        if(!fieldContact(sdfLoad(k),s,asfloat(packet[base]),prev,pos,hit)) continue;
        bool single=fixedBody && oneWay<12;
        if(single) ++oneWay;
        if(write)
        {
            if(count>=expected) { fail(INVALID); return; }
            // Static entries use the local normal, including diffuse particles.
            // Dynamic entries and static spill use the world normal.
            if(!single) hit.xyz=rotatePoint(s.rotation,hit.xyz,false);
            if(!all(isfinite(hit))) { fail(INVALID); return; }
            uint j=p.base+8*(first+count);
            for(uint l=0;l<4;++l) dst[j+l]=asuint(hit[l]);
            dst[j+4]=i; dst[j+5]=s.id.y; dst[j+6]=s.id.z;
            dst[j+7]=p.diffuse==SCENE_DIFFUSE?s.passBase+SDF_PASS:(single && p.diffuse==0?0xfffffffeu:info.z);
        }
        ++count;
    }
    if(!write) dst[temp]=count|(oneWay<<28);
    else if(count!=expected) fail(INVALID);
}
