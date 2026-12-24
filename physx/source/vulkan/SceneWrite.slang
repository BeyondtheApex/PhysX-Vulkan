// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
#include "RigidInertia.slangh"
struct Params
{
    uint nodes,count,indices,base;
    uint pose,linear,angular,force,torque;
    uint status,rowSize,stage,stride;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> scene;
[[vk::binding(1,0)]] StructuredBuffer<uint> indices;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> packet;

float3 load3(uint i) { return asfloat(uint3(data[i],data[i+1],data[i+2])); }
static const uint none=0xffffffffu;

// The first dispatch owns only a provisional result. The output pose is
// also the input of SceneShapes. Commit waits for both validation passes.
[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.rowSize;
    if(i>=p.count) return;
    uint dst=p.base+i*8;
    if(p.stage!=0)
    {
        uint status=packet[0].x|(packet[0].y!=0 ? 1u<<27 : 0u);
        if(i==0 && p.status!=none) data[p.status]=status;
        if(status!=0) return;
        uint node=packet[dst+1].w;
        uint meta=1+p.nodes+p.stride*node;
        if((packet[meta].y&1)==0) return;
        uint b=14*node;
        if(p.pose!=none)
        {
            scene[b+7]=packet[dst];
            scene[b+8]=uint4(packet[dst+1].xyz,0);
        }
        if(p.linear!=none) scene[b]=uint4(packet[dst+4].xyz,scene[b].w);
        if(p.angular!=none) scene[b+1]=uint4(packet[dst+5].xyz,scene[b+1].w);
        if(p.force!=none) scene[b+12]=uint4(packet[dst+6].xyz,0);
        if(p.torque!=none) scene[b+13]=uint4(packet[dst+7].xyz,0);
        return;
    }
    uint node=indices[p.indices+i];
    if(node>=p.nodes) { InterlockedOr(packet[0].x,1u<<24); return; }
    uint meta=1+p.nodes+p.stride*node;
    uint4 header=packet[meta];
    if(header.x==0) { InterlockedOr(packet[0].x,1u<<24); return; }
    // Direct velocity edits are separate from prescribed kinematic
    // motion. External loads still require a dynamic target.
    if((header.y&2)!=0 && (p.force!=none || p.torque!=none))
    {
        InterlockedOr(packet[0].x,1u<<28); return;
    }
    uint old;
    InterlockedCompareExchange(packet[1+node].x,0,i+1,old);
    if(old!=0) { InterlockedOr(packet[0].x,1u<<25); return; }
    float4 world=float4(0,0,0,1);
    float3 pos=0;
    bool valid=true;
    if(p.pose!=none)
    {
        uint k=p.pose+i*7;
        float4 actor=float4(load3(k),asfloat(data[k+3]));
        valid=abs(length(actor)-1.0)<0.001;
        world=product(actor,asfloat(packet[meta+1]));
        pos=rotate(actor,asfloat(packet[meta+2].xyz))+load3(k+4);
        valid=valid && all(isfinite(world)) && all(isfinite(pos));
        packet[dst+2]=packet[meta+1];
        packet[dst+3]=packet[meta+2];
    }
    else if(p.torque!=none) world=asfloat(packet[meta+1]);
    packet[dst]=asuint(world);
    packet[dst+1]=uint4(asuint(pos),node);
    float3 lin=0,ang=0,force=0,torque=0;
    if(p.linear!=none) lin=load3(p.linear+i*3);
    if(p.angular!=none) ang=load3(p.angular+i*3);
    if(p.force!=none) force=load3(p.force+i*3)*asfloat(header.z);
    if(p.torque!=none)
    {
        Tensor t=inertia(world,asfloat(packet[meta+p.stride-1].xyz));
        torque=transform(t.x,t.y,t.z,load3(p.torque+i*3));
    }
    packet[dst+4]=uint4(asuint(lin),header.x-1);
    packet[dst+5]=uint4(asuint(ang),0);
    packet[dst+6]=uint4(asuint(force),0);
    packet[dst+7]=uint4(asuint(torque),0);
    if(!valid || !all(isfinite(lin)) || !all(isfinite(ang)) || !all(isfinite(force)) || !all(isfinite(torque)))
        InterlockedOr(packet[0].x,1u<<26);
}
