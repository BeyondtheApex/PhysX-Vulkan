// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Penetration refinement for curved particle cores, adapted from GuRefGjkEpa.h.
// Run after the contact scan so only actual contacts can need a polytope.
#define PX_PARTICLE_CORES 1
#define PX_CORE_DEPTH 1
#include "ParticlePrimitives.slang"

// A particle has one support point. Store world-space core supports once,
// and pack each triangle into three 5-bit indices. Face order determines
// tie breaking, including swap-removal of visible faces and paired edges.
bool depthPlane(float3 a,float3 b,float3 c,bool seed,out float4 plane)
{
    // Seed faces share a reversed edge. Preserve the product rounded
    // before each FMA in the initial pair and the later expansion fan.
    // Small changes can select opposite faces of a symmetric core.
    precise float3 n=seed?
        -coreCross(c-a,b-a)+coreCross(c-b,a-b)-coreCross(b-c,a-c):
         coreCross(b-a,c-a)+coreCross(c-b,a-b)+coreCross(a-c,b-c);
    float len=sqrt(lengthSq(n));
    plane=0;
    if(!(len>=1.192092896e-7f)) return false;
    n*=1.f/max(len,1.192092896e-7f);
    // The first product is rounded before the Y/Z FMAs. It decides
    // which near-tied face wins at symmetric penetrations.
    precise float mx=n.x*(-a.x);
    plane=float4(n,fma(n.z,-a.z,fma(n.y,-a.y,mx)));
    return all(isfinite(plane));
}

float4 coreDepth(uint kind,float3 point,float3 center,float4 q,float3 a,float3 initial)
{
    float3 vertex[32];
    float4 planes[60];
    uint ids[60],edges[90];
    const float eps=1.192092896e-7f;
    float weld=max(eps,.02f*max(a.x,max(a.y,a.z)));
    float3 right=abs(initial.y)<=.9999f?float3(initial.z,0,-initial.x):float3(1,0,0);
    right*=1.f/max(sqrt(lengthSq(right)),eps);
    float3 up=coreCross(initial,right);
    if(abs(initial.y)>.9999f) up*=1.f/max(sqrt(lengthSq(up)),eps);
    uint count=0,faces=0;
    float4 best=0;
    float peak=-3.402823466e+38f;
    for(uint iter=0;iter<36 && count<32;++iter)
    {
        float3 axis;
        float4 face=0;
        if(count<3)
        {
            if(iter>=6) break;
            axis=iter<2?initial:(iter<4?right:up);
            if((iter&1)!=0) axis=-axis;
        }
        else
        {
            face=planes[0];
            for(uint i=1;i<faces;++i)
                if(planes[i].w>face.w) face=planes[i];
            axis=face.xyz;
        }
        float3 v=coreSupport(kind,-axis,q,a,center);
        bool repeated=false;
        for(uint i=count;i>0;--i)
        {
            if(lengthSq(vertex[i-1]-v)<weld*weld)
            { v=vertex[i-1]; repeated=true; break; }
        }
        float3 d=point-v;
        if(count>=3)
        {
            float proj=inner(d,-axis);
            if(proj>peak) { peak=proj; best=face; }
            if(repeated || proj>=face.w-.01f*eps) break;
        }
        else if(repeated) continue;
        uint tip=count++;
        vertex[tip]=v;
        if(count<3) continue;
        if(count==3)
        {
            float3 x=point-vertex[0],y=point-vertex[1];
            float4 f,g;
            if(!depthPlane(x,y,d,true,f) || !depthPlane(y,x,d,true,g)) break;
            planes[0]=f; planes[1]=g;
            ids[0]=(2<<10)|(1<<5); ids[1]=(2<<10)|1;
            faces=2;
            continue;
        }
        uint size=0;
        for(uint k=faces;k>0;--k)
        {
            float4 f=planes[k-1];
            if(inner(f.xyz,d)+f.w<=.01f*eps) continue;
            uint packed=ids[k-1];
            for(uint j=0;j<3;++j)
            {
                uint edge=packed&1023;
                packed=(packed>>5)|((packed&31)<<10);
                uint reverse=((edge&31)<<5)|(edge>>5);
                bool add=true;
                for(uint e=size;e>0;--e)
                    if(edges[e-1]==reverse)
                    {
                        --size;
                        edges[e-1]=edges[size];
                        add=false;
                        break;
                    }
                if(add)
                {
                    if(size>=90) return 0;
                    edges[size++]=edge;
                }
            }
            --faces;
            ids[k-1]=ids[faces]; planes[k-1]=planes[faces];
        }
        if(size==0 || faces+size>60) break;
        for(uint i=0;i<size;++i)
        {
            uint edge=edges[i];
            float4 f;
            if(!depthPlane(point-vertex[edge&31],point-vertex[edge>>5],d,false,f))
                return float4(-best.xyz,best.w);
            ids[faces]=edge|(tip<<10);
            planes[faces++]=f;
        }
    }
    return float4(-best.xyz,best.w);
}

[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint i=128*(group.x+p.width*group.y)+lane;
    if(i>=p.live || status[0]!=0) return;
    uint start=dst[4+i],end=dst[5+i];
    if(start>end || end>p.limit) { fail(INVALID); return; }
    for(uint k=start;k<end;++k)
    {
        uint j=p.base+8*k;
        if((dst[j+4]&DEPTH_BIT)==0) continue;
        uint slot=dst[j+5];
        if(slot>=p.count) { fail(INVALID); return; }
        Shape s=readShape(slot);
        float3 point=readPosition(2*p.n+i);
        uint kind=s.id.x-CORE;
        float3 axis=coreAxis(kind,point,s.center.xyz,s.rotation,s.dimensions.xyz);
        float4 hit=coreDepth(kind,point,s.center.xyz,s.rotation,s.dimensions.xyz,-axis);
        if(!all(isfinite(hit))) { fail(INVALID); return; }
        // No initial face for a collapsed core. Keep its analytic projection.
        if(any(hit.xyz!=0.f))
        {
            hit.w-=p.rest+s.dimensions.w;
            if(!isfinite(hit.w)) { fail(INVALID); return; }
            for(uint l=0;l<4;++l) dst[j+l]=asuint(hit[l]);
        }
        dst[j+4]=i;
        dst[j+5]=s.id.y;
    }
}
