// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// femClothPrimitives.cu, cloth_sdfMeshContactGenLaunch. The stock cloth
// kernel disables subdivision. One invocation owns a complete face query.
#define PX_SURFACE_SDF
#include "SurfaceClip.slangh"
#include "SurfaceWitness.slangh"
#include "SDF.slangh"
#include "SDFTriangleSearch.slangh"

float3 scaled(float4 rotation,float3 invScale,float3 v)
{
    return boxRotate(conjugateBox(rotation),boxRotate(rotation,v)*invScale);
}
float3 unitOrZero(float3 x)
{
    // PxSdfSampleWithGrad uses getNormalized(), which evaluates a
    // reciprocal square root. Keep the search's normalize() separate.
    float len2=sq(x);
    return len2>0?x*rsqrt(len2):float3(0);
}
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint index=tid.x+tid.y*p.row;
    // Padded lanes of the final dispatch row may wrap at UINT32_MAX.
    if(index<tid.x || index>=p.tris*p.fields) return;
    uint triangle=index%p.tris;
    uint4 face=pins[triBase()+triangle];
    if(filtered(face.x) && filtered(face.y) && filtered(face.z)) return;
    uint at=terrainBase()+5*(p.terrain-p.fields+index/p.tris);
    float4 origin=asfloat(pins[at]),q=asfloat(pins[at+1]);
    float4 material=asfloat(pins[at+2]),rotation=asfloat(pins[at+4]);
    float3 scale=asfloat(pins[at+3].xyz);
    uint slot=pins[at+3].w;
    if(p.words<18 || slot>=p.words-1) { fail(8192); return; }
    uint offset=atlas[slot+1];
    if(offset==0 || offset>p.words-17) { fail(8192); return; }
    SdfField s=sdfLoad(offset);

    float4 inverse=conjugateBox(q);
    float3 shift=boxRotate(inverse,-origin.xyz);
    float3 a=boxRotate(inverse,state[face.x].xyz)+shift;
    float3 b=boxRotate(inverse,state[face.y].xyz)+shift;
    float3 c=boxRotate(inverse,state[face.z].xyz)+shift;
    float3 center=(a+b+c)*(1.f/3.f);
    float3 extent=abs(scale),invScale=1.f/scale;
    float least=min(extent.x,min(extent.y,extent.z));
    float radius=sqrt(max(sq(a-center),max(sq(b-center),sq(c-center))))/least;
    float limit=origin.w/least;
    if(sdfDistance(s,scaled(rotation,invScale,center))>=radius+limit) return;
    Tri local;
    local.a=scaled(rotation,invScale,a);
    local.b=scaled(rotation,invScale,b);
    local.c=scaled(rotation,invScale,c);
    float3 x=search(s,local.a,local.b,local.c);
    float3 boundary=clamp(x,s.lower,s.upper);
    float sep=sdfSample(s,(boundary-s.lower)*s.invDx);
    if(sep>=limit) return;
    float3 difference=x-boundary;
    float3 grad=unitOrZero(sdfRaw(s,x,false).xyz);
    float3 dir=unitOrZero(fma(grad,abs(sep).xxx,difference));
    if(sep==0 && sq(difference)==0) dir=grad;
    sep+=inner(dir,difference);
    if(sep>=limit) return;
    dir=scaled(rotation,invScale,dir);
    // The CUDA cloth kernel scales both direction and separation by
    // rsqrt after transforming the normal. Rounding sqrt separately can
    // shift the next frame's SDF sample on nonuniformly scaled shapes.
    float len2=sq(dir);
    if(len2>0)
    {
        float f=rsqrt(len2);
        dir*=f;
        sep*=f;
    }
    if(sep>=origin.w) return;
    float3 weights=terrainWeights(local,x);
    float3 n=-boxRotate(q,dir);
    float mu=friction(material.x,asfloat(face.w),asuint(material.y));
    precise float pen=(sep-material.z)+mass(movement(face.xyz,weights),n);
    writeRow(0x80000000u|triangle,n,pen,mu,weights,asuint(material.y),boxRotate(q,scaled(rotation,scale,x))+origin.xyz);
}
