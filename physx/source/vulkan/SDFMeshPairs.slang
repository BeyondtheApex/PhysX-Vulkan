// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
#include "SDFEditBasis.slangh"
struct Params { uint count,width,directions,limit,managers; };
[[vk::push_constant]] ConstantBuffer<Params> pc;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> atlas;
[[vk::binding(0,0)]] StructuredBuffer<uint4> packet;
[[vk::binding(1,0)]] StructuredBuffer<float4> poses;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> descriptors;

void direction(uint src,uint dst,uint index,uint first,uint mode,uint manager,
               float4 q,float3 t,float distance,bool keep)
{
    uint4 source=packet[src+2];
    uint slot=packet[dst+2].y;
    if(slot>=pc.limit) InterlockedOr(atlas[0],64u);
    else if(atlas[1+slot]==0) InterlockedOr(atlas[0],64u);
    uint base=5*index;
    descriptors[base]=uint4(packet[dst].xyz,asuint(distance));
    descriptors[base+1]=packet[dst+1];
    descriptors[base+2]=asuint(q);
    descriptors[base+3]=uint4(asuint(t),slot);
    descriptors[base+4]=uint4(mode,manager,first,keep ? source.w : 0);
    base=5*pc.directions+2*index;
    descriptors[base]=uint4(packet[src].xyz,source.x);
    descriptors[base+1]=packet[src+1];
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*pc.width;
    if(i>=pc.count) return;
    uint start=i*9;
    uint4 x=packet[start+2],y=packet[start+6];
    uint4 mx=packet[start+3],my=packet[start+7];
    uint4 job=packet[start+8];
    bool flip=x.y!=0xffffffffu && (y.y==0xffffffffu ||
              (mx.y==0 && my.y!=0) || (mx.y==my.y && y.z<x.z));
    uint a=start+(flip?4:0),b=start+(flip?0:4);
    bool dual=packet[a+2].y!=0xffffffffu;
    uint ia=2*packet[a].w,ib=2*packet[b].w;
    float4 qa=poses[ia],pa=poses[ia+1],qb=poses[ib],pb=poses[ib+1];
    float4 q=product(float4(-qb.xyz,qb.w),qa);
    float3 t=rotateInv(qb,pa.xyz-pb.xyz);
    float distance=pa.w+pb.w;
    if(!all(isfinite(q)) || !all(isfinite(t)) || !isfinite(distance))
        InterlockedOr(atlas[0],64u);
    uint header=7*pc.directions+5*pc.managers;
    uint4 filter=descriptors[header-pc.managers+i];
    if(filter.x>=4) InterlockedOr(atlas[0],128u);
    bool keep=filter.x>0 && filter.x<4;
    job.x=filter.w+descriptors[header+1+i/128].y;
    uint roots=keep ? packet[a+2].w : 0;
    uint edit=mx.z<<2;
    if(edit!=0) t=editOffset(qb,pa.xyz-pb.xyz);
    // Edited hits use the SDF's own world transform in each direction.
    // The shared frame carries the forward mesh-to-field transform.
    direction(a,b,job.y,job.x,edit|(dual?0u:1u),edit!=0 ? i : job.z,
              edit!=0 ? qb : q,edit!=0 ? pb.xyz : t,distance,keep);
    if(dual)
    {
        direction(b,a,job.y+1,job.x+roots,edit|3u,edit!=0 ? i : job.z,
                  edit!=0 ? qa : q,edit!=0 ? pa.xyz : t,distance,keep);
        if(keep) roots+=packet[b+2].w;
    }
    uint frame=7*pc.directions+4*i;
    descriptors[frame]=asuint(edit!=0 ? q : qb);
    descriptors[frame+1]=uint4(asuint(edit!=0 ? t : pb.xyz),uint(flip));
    descriptors[frame+2]=uint4(job.z,mx.x,my.x,job.w);
    descriptors[frame+3]=uint4(job.y,dual?2:1,job.x,roots);
}
