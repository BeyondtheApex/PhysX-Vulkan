// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
struct Params { uint pairs,jobBase,rowSize; float lengthScale; };
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> packet;
[[vk::binding(1,0)]] StructuredBuffer<uint4> integrated;
[[vk::binding(2,0)]] StructuredBuffer<uint4> history;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> queries;

uint4 shapeRow(uint base,uint source,uint row)
{
    if(source==0xffffffffu) return packet[base+6+row];
    return integrated[source*4+row];
}

// Compare unchanged manager geometry against its original storage offset,
// not the new offset after a mesh pack rebuild. An edited heightfield has
// no prior base and must not reuse a manifold, even at the same address.
bool reuse(uint old,uint manager,uint flip,uint4 a,uint4 b,uint radius,uint height,uint4 polyScale,
           uint4 polyQ,uint4 scale,uint4 scaleQ)
{
    uint4 previous=history[old+10];
    if(b.w==0xffffffffu || previous.x!=b.w || previous.y!=manager || previous.z!=b.x ||
       history[old+9].z!=flip || history[old+2].w!=radius || history[old+5].w!=height) return false;
    if(a.z!=0 && a.z!=0xffffffffu && a.w==0) return false;
    if(any(history[old+11]!=uint4(polyScale.xyz,a.w)) || any(history[old+12]!=polyQ)) return false;
    return all(history[old+7]==scale) && all(history[old+8]==scaleQ);
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.rowSize;
    if(i>=p.pairs) return;
    uint4 job=packet[p.jobBase+2*i],flags=packet[p.jobBase+2*i+1];
    uint s=10*job.x,m=10*job.y;
    uint4 a=packet[s],b=packet[m],sr=packet[s+5],mr=packet[m+5];
    uint4 lo=shapeRow(s,sr.y,2),hi=shapeRow(s,sr.y,3);
    uint4 polyScale=packet[s+1],polyQ=packet[s+2],scale=packet[m+1],scaleQ=packet[m+2];
    uint4 local=packet[s+3],extent=packet[s+4];
    uint margin=local.w;
    float3 center=0;
    if(a.z==0xfffffffeu)
    {
        float3 size=asfloat(packet[m+4].xyz);
        margin=asuint(0.5*min(0.25*min(size.x,min(size.y,size.z)),0.05*p.lengthScale));
    }
    else if(a.z!=0)
    {
        float3 size=asfloat(extent.xyz);
        margin=asuint(min(0.25*min(size.x,min(size.y,size.z)),0.05*p.lengthScale));
        if(a.z!=0xffffffffu)
        {
            float4 rot=asfloat(polyQ);
            center=rotateInv(rot,asfloat(polyScale.xyz)*rotate(rot,asfloat(local.xyz)));
        }
    }
    uint slot=0,prior=0;
    if(job.w!=0)
    {
        uint old=(job.w-1)*13;
        // A mesh teleported by the application does not have an integrated
        // pose in this frame. Regenerate its vertex-plane feature set. The
        // plane itself can be static and have no integrated entry at all.
        bool edit=a.z==0xfffffffeu && (mr.y==0xffffffffu ||
            any(history[old+2].xyz!=shapeRow(s,sr.y,1).xyz) || any(history[old+3]!=shapeRow(s,sr.y,0)));
        if(!edit && reuse(old,job.z,flags.y,a,b,margin,extent.w,polyScale,polyQ,scale,scaleQ))
        {
            slot=job.w;
            if(b.z!=b.w) prior=b.w+1;
        }
    }
    uint dst=i*13;
    queries[dst]=uint4(lo.xyz,sr.x);
    queries[dst+1]=uint4(lo.w,hi.xy,mr.x);
    queries[dst+2]=uint4(shapeRow(s,sr.y,1).xyz,margin);
    queries[dst+3]=shapeRow(s,sr.y,0);
    queries[dst+4]=uint4(asuint(center),prior);
    queries[dst+5]=uint4(shapeRow(m,mr.y,1).xyz,extent.w);
    queries[dst+6]=shapeRow(m,mr.y,0);
    queries[dst+7]=scale;
    queries[dst+8]=scaleQ;
    queries[dst+9]=uint4(a.y,b.y,flags.y,flags.x);
    queries[dst+10]=uint4(b.z,job.z,b.x,slot);
    queries[dst+11]=uint4(polyScale.xyz,a.z);
    queries[dst+12]=polyQ;
}
