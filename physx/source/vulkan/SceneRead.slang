// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
struct Params
{
    uint nodes,resident,count,indices;
    uint pose,linear,angular,linAccel,angAccel,status,rowSize,stage;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> scene;
[[vk::binding(1,0)]] StructuredBuffer<uint> indices;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> packet;

float3 load3(uint i) { return asfloat(uint3(packet[i],packet[i+1],packet[i+2])); }
float4 load4(uint i) { return float4(load3(i),asfloat(packet[i+3])); }
void store3(uint i,float3 v)
{
    data[i]=asuint(v.x);
    data[i+1]=asuint(v.y);
    data[i+2]=asuint(v.z);
}
void vectorField(uint dst,uint i,uint row,uint field,uint mask,inout uint src,inout bool valid)
{
    if(dst==0xffffffffu) return;
    float3 v;
    if((mask&field)!=0)
    {
        v=load3(src);
        src+=3;
        if((mask&64)!=0 && field<=4)
        {
            uint base=row-(field==4?1u:0u);
            if((scene[base+12].w&(field>>1))!=0) v=asfloat(scene[row].xyz);
        }
    }
    else v=asfloat(scene[row].xyz);
    if(p.stage!=0) store3(dst+3*i,v);
    else if(!all(isfinite(v))) valid=false;
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.rowSize;
    if(i>=p.count) return;
    if(p.stage!=0)
    {
        uint status=packet[0];
        if(i==0 && p.status!=0xffffffffu) data[p.status]=status;
        if(status!=0) return;
    }
    uint node=indices[p.indices+i];
    if(node>=p.nodes) { InterlockedOr(packet[0],1u<<24); return; }
    uint src=packet[1+node];
    if(src==0) { InterlockedOr(packet[0],1u<<24); return; }
    uint mask=0;
    if(src!=1) mask=packet[src++];
    bool valid=true;
    uint b=14*node;
    if(p.pose!=0xffffffffu)
    {
        float4 world,local;
        float3 pos,offset;
        if((mask&1)!=0)
        {
            world=load4(src);
            pos=load3(src+4);
            local=load4(src+7);
            offset=load3(src+11);
            src+=14;
        }
        else
        {
            world=asfloat(scene[b+7]);
            pos=asfloat(scene[b+8].xyz);
            local=asfloat(scene[b+9]);
            offset=asfloat(scene[b+10].xyz);
        }
        float4 q=product(world,float4(-local.xyz,local.w));
        precise float3 v=rotate(world,rotateInv(local,-offset))+pos;
        if(p.stage==0) valid=all(isfinite(q)) && all(isfinite(v));
        else
        {
            uint dst=p.pose+7*i;
            store3(dst,q.xyz);
            data[dst+3]=asuint(q.w);
            store3(dst+4,v);
        }
    }
    uint a=14*p.resident+3*node;
    vectorField(p.linear,i,b,2,mask,src,valid);
    vectorField(p.angular,i,b+1,4,mask,src,valid);
    if((mask&32)!=0)
    {
        float inverseDt=asfloat(packet[src++]);
        for(uint k=0;k<2;++k) if((mask&(8u<<k))!=0)
        {
            float3 value=(load3(src)-asfloat(scene[b+k].xyz))*inverseDt;
            src+=3;
            if(p.stage!=0) store3((k==0?p.linAccel:p.angAccel)+3*i,value);
            else if(!all(isfinite(value))) valid=false;
        }
    }
    else
    {
        vectorField(p.linAccel,i,a+1,8,mask,src,valid);
        vectorField(p.angAccel,i,a+2,16,mask,src,valid);
    }
    if(!valid) InterlockedOr(packet[0],1u<<26);
}
