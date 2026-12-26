// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
struct Params
{
    uint nodes,count,indices,pose,linear,angular,status,rowSize,stage,writing;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> scene;
[[vk::binding(1,0)]] StructuredBuffer<uint> indices;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> packet;

void store3(uint i,float3 v)
{
    data[i]=asuint(v.x);
    data[i+1]=asuint(v.y);
    data[i+2]=asuint(v.z);
}
#include "SceneReadPose.slangh"

bool velocity(uint i,uint base,uint row)
{
    if(base==0xffffffffu) return true;
    uint at=base+i*3;
    if(p.writing!=0)
    {
        uint3 bits=uint3(data[at],data[at+1],data[at+2]);
        if(p.stage==0) return all(isfinite(asfloat(bits)));
        scene[row].xyz=bits;
    }
    else
    {
        float3 v=asfloat(scene[row].xyz);
        if(p.stage==0) return all(isfinite(v));
        store3(at,v);
    }
    return true;
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.rowSize;
    if(i>=p.count) return;
    if(p.stage!=0)
    {
        uint status=packet[0];
        if(i==0) data[p.status]=status;
        if(status!=0) return;
    }
    uint node=indices[p.indices+i];
    if(node>=p.nodes) { InterlockedOr(packet[0],1u<<24); return; }
    if(p.stage==0 && p.writing!=0)
    {
        // Each tile contains 32 rows of 128 nodes. Independent of wave size.
        uint word=(node>>12)*128u+(node&127u);
        uint bit=1u<<((node>>7)&31u);
        uint old;
        InterlockedOr(packet[1+word],bit,old);
        if((old&bit)!=0) { InterlockedOr(packet[0],1u<<25); return; }
    }
    // Both bindings stay live through the signal. A successful first pass
    // validated every index and component before any status or result write.
    uint b=14*node;
    bool valid=true;
    if(p.pose!=0xffffffffu)
        valid=outputPose(i,asfloat(scene[b+7]),asfloat(scene[b+8].xyz),
                         asfloat(scene[b+9]),asfloat(scene[b+10].xyz));
    if(!velocity(i,p.linear,b)) valid=false;
    if(!velocity(i,p.angular,b+1)) valid=false;
    if(!valid) InterlockedOr(packet[0],1u<<26);
}
