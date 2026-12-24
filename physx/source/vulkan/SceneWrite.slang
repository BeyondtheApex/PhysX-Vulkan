// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
#include "RigidInertia.slangh"
struct Params
{
    uint nodes,count,indices,base;
    uint pose,linear,angular,force,torque;
    uint status,rowSize,stage,stride,deviceMotion;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> scene;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> indices;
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
        if(i==0 && p.deviceMotion!=0 && (p.deviceMotion==1 || p.pose!=none)) { indices[0]=packet[0].x; indices[1]=packet[0].y; }
        if(status!=0) return;
        uint node=packet[dst+1].w;
        uint meta=1+p.nodes+p.stride*node;
        // A pending CPU mass-frame edit is applied at the next upload.
        // Update the old world frame for any intervening Direct torque.
        if(p.pose!=none && (packet[meta].y&4)!=0)
        {
            uint k=p.pose+i*7;
            float4 actor=float4(load3(k),asfloat(data[k+3]));
            float4 local=asfloat(uint4(packet[1+node].yzw,packet[meta].w));
            // The shape pass has consumed both local pose slots. Return
            // the actor orientation and world orientation of the old COM.
            packet[dst+2]=asuint(actor);
            packet[dst+3]=asuint(product(actor,local));
        }
        if(p.deviceMotion==1)
        {
            bool resident=(packet[meta].y&8)!=0;
            indices[4*(1+i)]=resident ? packet[meta].x : 0;
            if(!resident)
                for(uint k=0;k<8;++k)
                    for(uint c=0;c<4;++c) indices[4*(dst+k)+c]=packet[dst+k][c];
        }
        if((packet[meta].y&1)==0) return;
        uint b=14*node;
        if(p.pose!=none)
        {
            if((packet[meta].y&12)==12)
            {
                uint k=p.pose+i*7;
                float4 actor=asfloat(packet[dst+2]);
                scene[b+7]=asuint(product(actor,asfloat(scene[b+9])));
                scene[b+8]=uint4(asuint(rotate(actor,asfloat(scene[b+10].xyz))+load3(k+4)),0);
            }
            else
            {
                scene[b+7]=packet[dst];
                scene[b+8]=uint4(packet[dst+1].xyz,0);
            }
        }
        if(p.linear!=none) scene[b]=uint4(packet[dst+4].xyz,scene[b].w);
        if(p.angular!=none) scene[b+1]=uint4(packet[dst+5].xyz,scene[b+1].w);
        if(p.force!=none) scene[b+12].xyz=packet[dst+6].xyz;
        if(p.torque!=none) scene[b+13].xyz=packet[dst+7].xyz;
        if((packet[meta].y&16)!=0)
            scene[b+12].w|=(p.linear!=none?1u:0u)|(p.angular!=none?2u:0u)|
                            (p.force!=none?4u:0u)|(p.torque!=none?8u:0u);
        return;
    }
    uint node=indices[p.indices+i];
    if(node>=p.nodes) { InterlockedOr(packet[0].x,1u<<24); return; }
    uint meta=1+p.nodes+p.stride*node;
    uint4 header=packet[meta];
    if(header.x==0) { InterlockedOr(packet[0].x,1u<<24); return; }
    // The CUDA API writes one attribute at a time. A kinematic load
    // then has zero response. Preserve the strict multi-channel contract.
    bool kinematic=(header.y&2)!=0;
    bool load=p.force!=none || p.torque!=none;
    if(kinematic && load && (p.pose!=none || p.linear!=none || p.angular!=none ||
                            (p.force!=none && p.torque!=none)))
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
    else if(p.torque!=none)
    {
        if((header.y&8)!=0) world=asfloat(scene[14*node+7]);
        else world=asfloat(packet[meta+1]);
    }
    packet[dst]=asuint(world);
    packet[dst+1]=uint4(asuint(pos),node);
    float3 lin=0,ang=0,force=0,torque=0;
    if(p.linear!=none) lin=load3(p.linear+i*3);
    if(p.angular!=none) ang=load3(p.angular+i*3);
    if(p.force!=none)
    {
        float3 value=load3(p.force+i*3);
        valid=valid && all(isfinite(value));
        if(!kinematic) force=value*asfloat(header.z);
    }
    if(p.torque!=none)
    {
        float3 value=load3(p.torque+i*3);
        valid=valid && all(isfinite(value));
        if(!kinematic)
        {
            Tensor t=inertia(world,asfloat(packet[meta+p.stride-1].xyz));
            torque=transform(t.x,t.y,t.z,value);
        }
    }
    packet[dst+4]=uint4(asuint(lin),header.x-1);
    packet[dst+5]=uint4(asuint(ang),0);
    packet[dst+6]=uint4(asuint(force),0);
    packet[dst+7]=uint4(asuint(torque),0);
    if(!valid || !all(isfinite(lin)) || !all(isfinite(ang)) || !all(isfinite(force)) || !all(isfinite(torque)))
        InterlockedOr(packet[0].x,1u<<26);
}
