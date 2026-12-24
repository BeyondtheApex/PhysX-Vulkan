// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// ConvexCoreCollision.cu handles one leaf at a time. Keep that order and
// the original 32-contact reduction boundaries independent of subgroup size.
#include "RigidMath.slangh"
struct Params { uint count,width,records,poses; };
struct Job {
    float3 size; uint type;
    float3 scale; float margin;
    float4 scaleQ;
    uint base,core,mesh,flip;
    uint4 info;
};
[[vk::push_constant]] ConstantBuffer<Params> pc;
[[vk::binding(0,0)]] StructuredBuffer<uint4> geometry;
[[vk::binding(1,0)]] StructuredBuffer<Job> jobs;
[[vk::binding(2,0)]] StructuredBuffer<float4> poses;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> output;
float sq(float3 v) { return inner(v,v); }
#define CORE_MESH_QUERY
#define CORE_POINT_COUNT 3
#include "ConvexCorePoints.slangh"

// PxMeshScale::toMat33 transforms bounds with the inverse scale and
// vertices with the forward scale, also preserving negative determinants.
struct ScaleMatrix { float3 x,y,z; };
ScaleMatrix scaling(float4 q,float3 s)
{
    float3 x,y,z;
    rotationRows(q,x,y,z);
    ScaleMatrix m;
    m.x=transform(x*s.x,y*s.y,z*s.z,float3(x.x,y.x,z.x));
    m.y=transform(x*s.x,y*s.y,z*s.z,float3(x.y,y.y,z.y));
    m.z=transform(x*s.x,y*s.y,z*s.z,float3(x.z,y.z,z.z));
    return m;
}
float3 scaled(ScaleMatrix m,float3 v) { return transform(m.x,m.y,m.z,v); }
float3 supportWorld(Shape s,float3 d)
{
    return mad(d,asfloat(s.mesh.y),rotate(s.q,coreSupport(s.mesh.x,s.size,rotateInv(s.q,d)))+s.pos);
}
float getBounds(Shape s,float distance,ScaleMatrix inverseScale,out float3 lo,out float3 hi)
{
    float3 a=0,b=0;
    [unroll] for(uint i=0;i<3;i++)
    {
        float3 d=0;
        d[i]=1;
        a[i]=supportWorld(s,-d)[i]-distance;
        b[i]=supportWorld(s,d)[i]+distance;
    }
    float3 center=scaled(inverseScale,(a+b)*.5);
    float3 extent=(b-a)*.5;
    float3 halfSize=transform(abs(inverseScale.x),abs(inverseScale.y),abs(inverseScale.z),extent);
    lo=center-halfSize;
    hi=center+halfSize;
    float3 span=hi-lo;
    return min(span.x,min(span.y,span.z))*.0001;
}

groupshared uint prefix[32],selected;
groupshared float4 hits[136]; // 32 triangles x 4 points plus eight merge slots
groupshared float3 normals[128];
groupshared uint patches,counts[16];
groupshared float3 axisOf[16];
groupshared float4 retained[64];

uint deepest(uint start,uint mask)
{
    uint id=firstbitlow(mask);
    [loop] for(uint rest=mask&(mask-1);rest!=0;rest&=rest-1)
    {
        uint i=firstbitlow(rest);
        if(hits[start+i].w<hits[start+id].w) id=i;
    }
    return id;
}
uint reducePoints(uint start,uint mask,float3 n,uint first)
{
    float3 origin=hits[start+first].xyz;
    uint far=first;
    float dist=-1;
    [loop] for(uint rest=mask;rest!=0;rest&=rest-1)
    {
        uint i=firstbitlow(rest);
        float d=sqrt(sq(origin-hits[start+i].xyz));
        if(d>dist) { dist=d; far=i; }
    }
    float3 side=orderedCross(n,hits[start+far].xyz-origin);
    uint low=first,high=first;
    float lo=coreInf,hi=-coreInf;
    [loop] for(uint rest=mask;rest!=0;rest&=rest-1)
    {
        uint i=firstbitlow(rest);
        float d=inner(side,hits[start+i].xyz-origin);
        if(d<lo) { lo=d; low=i; }
        if(d>hi) { hi=d; high=i; }
    }
    return (1u<<first)|(1u<<far)|(1u<<low)|(1u<<high);
}
uint findPatch(float3 n)
{
    uint nearest=0;
    float best=0;
    [loop] for(uint i=0;i<patches;i++)
    {
        float similarity=inner(n,axisOf[i]);
        if(similarity>best) { nearest=i; best=similarity; }
    }
    if(best>.999) return nearest;
    uint slot=patches;
    if(patches<16) patches++;
    else
    {
        // Prefer the more distinct new normal. Replace the shallower
        // patch in the closest existing pair.
        [loop] for(uint a=0;a<16;a++) [loop] for(uint b=a+1;b<16;b++)
        {
            float similarity=inner(axisOf[a],axisOf[b]);
            if(similarity>best)
            {
                slot=retained[4*a].w>retained[4*b].w ? a : b;
                best=similarity;
            }
        }
        if(slot==16) return 16;
    }
    axisOf[slot]=n;
    counts[slot]=0;
    return slot;
}
void mergePoints(uint total)
{
    [loop] for(uint start=0;start<total;start+=32)
    {
        uint mask=0xffffffffu>>(32-min(32u,total-start));
        while(mask!=0)
        {
            uint first=deepest(start,mask);
            float3 n=normals[start+first];
            uint same=1u<<first;
            [loop] for(uint rest=mask;rest!=0;rest&=rest-1)
            {
                uint i=firstbitlow(rest);
                if(inner(n,normals[start+i])>.999) same|=1u<<i;
            }
            mask&=~same;
            uint slot=findPatch(n);
            if(slot==16) continue;
            uint winner=reducePoints(start,same,n,first),k=0;
            [loop] for(uint r=winner;r!=0;r&=r-1) hits[128+k++]=hits[start+firstbitlow(r)];
            [loop] for(uint j=0;j<counts[slot];j++) hits[128+k++]=retained[4*slot+j];
            uint active=(1u<<k)-1;
            first=deepest(128,active);
            winner=reducePoints(128,active,n,first);
            uint far=countbits(winner&((1u<<first)-1));
            counts[slot]=countbits(winner);
            k=0;
            [loop] for(uint r=winner;r!=0;r&=r-1)
            {
                uint index=k==0 ? far : k==far ? 0 : k;
                retained[4*slot+index]=hits[128+firstbitlow(r)];
                k++;
            }
        }
    }
}

void collideLeaf(uint lane,Shape core,float distance,ScaleMatrix m,float triMargin,
                 uint verts,uint vertexCount,uint start,uint count,float4 meshQ,float3 meshPos)
{
    float3 normal=0;
    float4 points[4];
    uint n=0;
    if(lane<count)
    {
        uint3 indices=geometry[verts+vertexCount+3*(start+lane)].xyz;
        if(any(indices>=vertexCount)) InterlockedOr(status[0],2u);
        else
        {
            Shape tri=(Shape)0;
            tri.mesh=uint2(6,asuint(triMargin));
            tri.q.w=1;
            [loop] for(uint j=0;j<3;j++) tri.corners[j]=scaled(m,asfloat(geometry[verts+indices[j]].xyz));
            float3 face=coreUnit(orderedCross(tri.corners[1]-tri.corners[0],tri.corners[2]-tri.corners[0]));
            float3 pa,pb,axis;
            float margin=asfloat(core.mesh.y);
            if(convexCoreDistance(core,tri,margin+triMargin+distance,pa,pb,axis) && inner(face,axis)>=-1e-5)
                n=coreClip(core,tri,mad(-axis,margin,pa),mad(axis,triMargin,pb),axis,normal,points);
        }
    }
    prefix[lane]=n;
    GroupMemoryBarrierWithGroupSync();
    if(lane==0)
    {
        uint sum=0;
        [loop] for(uint i=0;i<32;i++) { sum+=prefix[i]; prefix[i]=sum; }
    }
    GroupMemoryBarrierWithGroupSync();
    uint offset=prefix[lane]-n;
    [loop] for(uint i=0;i<n;i++)
    {
        hits[offset+i]=float4(rotate(meshQ,points[i].xyz)+meshPos,points[i].w);
        normals[offset+i]=rotate(meshQ,normal);
        if(!all(isfinite(points[i])) || !all(isfinite(normal))) InterlockedOr(status[0],4u);
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane==0 && status[0]==0) mergePoints(prefix[31]);
    GroupMemoryBarrierWithGroupSync();
}

void traverse(Job job,uint lane)
{
    if(job.base>=pc.records || job.mesh>=pc.poses || job.core>=pc.poses)
    {
        if(lane==0) status[0]=1;
        return;
    }
    uint4 h=geometry[job.base];
    uint left=pc.records-job.base;
    if(any(h.xyz==0) || h.x>=h.w || h.w>=left || h.y>left-h.w || h.z>(left-h.w-h.y)/3)
    {
        if(lane==0) status[0]=2;
        return;
    }
    float4 meshQ=poses[2*job.mesh],meshPos=poses[2*job.mesh+1];
    float4 corePos=poses[2*job.core+1];
    Shape core=(Shape)0;
    core.mesh=uint2(job.type,asuint(job.margin));
    core.size=job.size;
    core.q=product(conjugate(meshQ),poses[2*job.core]);
    core.pos=rotateInv(meshQ,corePos.xyz-meshPos.xyz);
    float distance=meshPos.w+corePos.w;
    float3 lo,hi;
    float margin=getBounds(core,distance,scaling(job.scaleQ,1/job.scale),lo,hi);
    if(!all(isfinite(lo)) || !all(isfinite(hi)) || !isfinite(margin) || !all(isfinite(core.q)) ||
       abs(inner(core.q.xyz,core.q.xyz)+core.q.w*core.q.w-1)>.02)
    {
        if(lane==0) status[0]=1;
        return;
    }
    ScaleMatrix m=scaling(job.scaleQ,job.scale);
    // BV32 return links preserve the descending (LIFO) child order.
    uint node=0,limit=32,visits=0;
    while(true)
    {
        if(node>=h.x || ++visits>h.x*33)
        {
            if(lane==0) status[0]=2;
            return;
        }
        uint4 row=geometry[job.base+1+node];
        if(row.x<=h.x || row.x>=h.w || row.y==0 || row.y>32 || row.y*2>h.w-row.x)
        {
            if(lane==0) status[0]=2;
            return;
        }
        if(lane==0) selected=0;
        GroupMemoryBarrierWithGroupSync();
        uint index=job.base+row.x;
        if(lane<min(row.y,limit))
        {
            float3 a=asfloat(geometry[index+2*lane].xyz),b=asfloat(geometry[index+2*lane+1].xyz);
            if(all(a<=hi) && all(b>=lo)) InterlockedOr(selected,1u<<lane);
        }
        GroupMemoryBarrierWithGroupSync();
        uint mask=selected;
        GroupMemoryBarrierWithGroupSync();
        if(mask==0)
        {
            if(node==0) return;
            node=row.z;
            limit=row.w-1;
            continue;
        }
        limit=firstbithigh(mask);
        uint child=geometry[index+2*limit].w;
        if((child&1)==0) { node=child>>1; limit=32; continue; }
        uint first=child>>7,count=(child>>1)&63;
        if(count==0 || count>32 || first>=h.z || count>h.z-first)
        {
            if(lane==0) status[0]=2;
            return;
        }
        collideLeaf(lane,core,distance,m,margin,job.base+h.w,h.y,first,count,meshQ,meshPos.xyz);
    }
}

[numthreads(32,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint index=group.x+group.y*pc.width;
    if(index>=pc.count) return;
    Job job=jobs[index];
    if(lane==0) { patches=0; status[0]=0; }
    GroupMemoryBarrierWithGroupSync();
    traverse(job,lane);
    GroupMemoryBarrierWithGroupSync();
    uint address=82*index;
    if(lane==0)
    {
        uint total=0;
        [loop] for(uint i=0;i<patches;i++) total+=counts[i];
        output[address]=uint4(status[0],patches,total,0);
        output[address+1]=job.info;
    }
    if(lane<patches)
    {
        uint dst=address+2+5*lane;
        float3 normal=axisOf[lane];
        output[dst]=uint4(asuint(job.flip!=0 ? -normal : normal),counts[lane]);
        [loop] for(uint i=0;i<counts[lane];i++) output[dst+1+i]=asuint(retained[4*lane+i]);
    }
}
