// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// In 5.9.1 the scalar Gu path handles rigid convex-core heightfields.
// Preserve the unfused products in the shared GJK and clipping expressions.
float fieldMad(float a,float b,float c)
{
    precise float p=a*b;
    precise float value=p+c;
    return value;
}
float3 fieldMad(float3 a,float3 b,float3 c)
{
    precise float3 p=a*b;
    precise float3 value=p+c;
    return value;
}
// Recover the final bit of scalar division and square root from FMA residuals.
float coreReciprocal(float x)
{
    precise float q=1.0/x;
    return mad(mad(-q,x,1.0),q,q);
}
float coreDivide(float a,float b)
{
    precise float q=a/b;
    return mad(mad(-q,b,a),1.f/b,q);
}
float fieldSqrt(float v)
{
    precise float r=sqrt(v);
    return r>0 ? mad(mad(-r,r,v),0.5/r,r) : 0;
}
float fieldInvLength(float a)
{
    precise float len=fieldSqrt(a);
    return coreReciprocal(max(len,1.17549435e-38));
}
// MSVC /fp:fast groups translation with the cross product in supportIndex.
// contactFace adds the margin offset to the axial projection first.
float3 fieldContactTransform(float4 q,float3 v,float3 p,float3 offset)
{
    precise float3 d=2*v;
    precise float dot2=q.x*d.x+q.y*d.y+q.z*d.z;
    precise float3 axial=d*(q.w*q.w-.5)+(q.xyz*dot2+offset);
    precise float3 translated=(q.yzx*d.zxy-q.zxy*d.yzx)*q.w+p;
    precise float3 result=axial+translated;
    return result;
}
float3 coreTransform(float4 q,float3 v,float3 p)
{
    return fieldContactTransform(q,v,p,0);
}
// MSVC reduces the plane dot product as two pairs.
float fieldSliceDistance(float3 n,float3 a,float offset)
{
    precise float d=(offset-n.z*a.z)-(n.x*a.x+n.y*a.y);
    return d;
}
#define CORE_FIELD_QUERY
#define mad fieldMad
#define sqrt fieldSqrt
#define rsqrt fieldInvLength
#include "CoreMeshPass.slangh"
#undef sqrt
#undef rsqrt
#undef mad
typedef Job Query;
#include "HeightField.slangh"

// Gu::Contact takes the first matching patch and retains its normal.
uint fieldPatch(float3 n)
{
    float nearest=-coreInf;
    [loop] for(uint i=0;i<patches;i++)
    {
        float sim=inner(n,axisOf[i]);
        if(sim>=.999) return i;
        nearest=max(nearest,sim);
    }
    uint slot=patches;
    if(patches<16) patches++;
    else
    {
        uint a=0,b=1;
        float best=-coreInf;
        [loop] for(uint i=0;i<16;i++) [loop] for(uint j=i+1;j<16;j++)
        {
            float d=inner(axisOf[i],axisOf[j]);
            if(d>best) { a=i; b=j; best=d; }
        }
        if(nearest>best) return 16;
        slot=retained[4*a].w>retained[4*b].w ? a : b;
    }
    axisOf[slot]=n;
    counts[slot]=0;
    return slot;
}
void fieldInsert(float4 point,float3 normal)
{
    uint slot=fieldPatch(normal);
    if(slot==16) return;
    uint base=4*slot,count=counts[slot]+1;
    float4 p[5];
    p[0]=point;
    [loop] for(uint i=1;i<count;i++) p[i]=retained[base+i-1];
    [loop] for(uint i=1;i<count;i++)
    {
        if(p[i-1].w<=p[i].w) break;
        p[i-1]=p[i];
        p[i]=point;
    }
    // reducePolygon(keep1st=true) keeps the deepest point, the farthest
    // and both lateral extremes, in that order and with absolute epsilon.
    retained[base]=p[0];
    counts[slot]=1;
    uint far=0;
    float best=0;
    [loop] for(uint i=1;i<count;i++)
    {
        float d=sq(p[i].xyz-p[0].xyz);
        if(d>best+coreEps) { far=i; best=d; }
    }
    if(far==0) return;
    retained[base+1]=p[far];
    float3 v=orderedCross(axisOf[slot],p[far].xyz-p[0].xyz);
    uint low=0,high=0;
    float lo=0,hi=0;
    [loop] for(uint i=1;i<count;i++)
    {
        float d=inner(v,p[i].xyz-p[0].xyz);
        if(d<lo-coreEps) { low=i; lo=d; }
        if(d>hi+coreEps) { high=i; hi=d; }
    }
    uint k=2;
    if(low!=0 && low!=far) retained[base+k++]=p[low];
    if(high!=0 && high!=far && high!=low) retained[base+k++]=p[high];
    counts[slot]=k;
}

void traverse(Job job,uint lane)
{
    if(job.base>=pc.records || job.mesh>=pc.poses || job.core>=pc.poses)
    {
        if(lane==0) status[0]=1;
        return;
    }
    uint4 h=geometry[job.base];
    uint2 size=h.yz;
    if(h.x!=fieldTag || any(size<2) || h.w>(1u<<29) || h.w/size.x!=size.y ||
       h.w!=size.x*size.y || ((h.w+3)>>2)>pc.records-job.base-1)
    {
        if(lane==0) status[0]=2;
        return;
    }
    float4 q=poses[2*job.mesh],pos=poses[2*job.mesh+1],corePos=poses[2*job.core+1];
    Shape core=(Shape)0;
    core.mesh=uint2(job.type,asuint(job.margin));
    core.size=job.size;
    core.q=product(conjugate(q),poses[2*job.core]);
    core.pos=rotateInv(q,corePos.xyz-pos.xyz);
    float distance=pos.w+corePos.w;
    // Transform the fattened local bounds before scaling into sample space.
    float3 extent=0;
    [unroll] for(uint i=0;i<3;i++)
    {
        float3 d=0;
        d[i]=1;
        extent[i]=coreSupport(job.type,core.size,d)[i]+job.margin+distance;
    }
    float3 x,y,z;
    rotationRows(core.q,x,y,z);
    float3 radius=float3(inner(abs(x),extent),inner(abs(y),extent),inner(abs(z),extent));
    float3 a=(core.pos-radius)*(1.f/job.scale),b=(core.pos+radius)*(1.f/job.scale);
    float3 lo=min(a,b),hi=max(a,b);
    if(!all(isfinite(a)) || !all(isfinite(b)) || !all(isfinite(core.q)) ||
       abs(sq(core.q.xyz)+core.q.w*core.q.w-1)>.02)
    {
        if(lane==0) status[0]=1;
        return;
    }
    if(any(lo.xz>float2(size-1)) || any(hi.xz<0)) return;
    uint2 first=min(size-2,uint2(max(lo.xz,0)));
    uint2 end=min(size-1,uint2(ceil(min(hi.xz,float2(size)))));
    if(any(end<=first)) return;
    uint2 span=end-first;
    uint total=2*span.x*span.y;
    // Enumerate the two triangles of each cell in row-major order. Holes
    // are independent per triangle. Both windings participate, margin zero.
    [loop] for(uint block=0;block<total;block+=32)
    {
        uint t=block+lane;
        uint cell=(first.x+(t>>1)/span.y)*size.y+first.y+(t>>1)%span.y;
        float3 normal=0;
        float4 points[4];
        uint n=0;
        if(t<total)
        {
            uint material=(fieldWord(job.base,cell)>>(16+8*(t&1)))&127;
            float4 heights=float4(fieldHeight(job.base,cell),fieldHeight(job.base,cell+1),
                fieldHeight(job.base,cell+size.y),fieldHeight(job.base,cell+size.y+1));
            if(material!=127 && !all(heights>hi.y) && !all(heights<lo.y))
            {
                Shape tri=(Shape)0;
                tri.mesh.x=6;
                tri.q.w=1;
                fieldTriangle(job,size.y,2*cell+(t&1),tri.corners[0],tri.corners[1],tri.corners[2]);
                float3 pa,pb,axis;
                if(convexCoreDistance(core,tri,job.margin+distance,pa,pb,axis))
                    n=coreClip(core,tri,fieldMad(-axis,job.margin,pa),pb,axis,normal,points);
            }
        }
        prefix[lane]=n;
        [loop] for(uint j=0;j<n;j++)
        {
            hits[lane*4+j]=float4(rotate(q,points[j].xyz)+pos.xyz,points[j].w);
            normals[lane*4+j]=rotate(q,normal);
            if(!all(isfinite(points[j])) || !all(isfinite(normal))) InterlockedOr(status[0],4u);
        }
        GroupMemoryBarrierWithGroupSync();
        if(lane==0 && status[0]==0)
            [loop] for(uint k=0;k<32;k++)
                [loop] for(uint j=0;j<prefix[k];j++)
                    fieldInsert(hits[4*k+j],normals[4*k+j]);
        GroupMemoryBarrierWithGroupSync();
    }
}
