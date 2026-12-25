// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
struct Params
{
    uint type,capacity,stride,indices;
    uint input,status,span,nested;
    uint width,items,stage;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> indices;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> packet;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> bank;

float3 xyzAt(uint offset) { return asfloat(uint3(packet[offset],packet[offset+1],packet[offset+2])); }
float4 quatAt(uint offset) { return float4(xyzAt(offset),asfloat(packet[offset+3])); }

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint index=tid.x+tid.y*p.width;
    if(index>=p.items) return;
    if(p.stage!=0)
    {
        uint status=packet[0];
        if(index==0 && p.status!=0xffffffffu) data[p.status]=status;
        if(status!=0) return;
    }
    uint query=index/max(p.span,1u);
    uint item=index-query*p.span;
    uint id=indices[p.indices+query];
    uint h=0;
    if(id<p.capacity) h=packet[1+id];
    if(h==0) { InterlockedOr(packet[0],1u<<24); return; }
    if(p.stage==0 && item==0)
    {
        uint old;
        InterlockedCompareExchange(packet[h],0u,1u,old);
        if(old!=0) InterlockedOr(packet[0],1u<<25);
    }
    if(p.span==0) return;
    uint j=item/p.nested;
    if(j>=packet[h+1]) return;
    uint t=p.type;
    uint key=packet[h+2];
    bool resident=(key&0x80000000u)!=0;
    uint base=key&0x7fffffffu;
    uint dst=base+j*p.stride;
    if(t==11 || t==13)
    {
        uint child=item%p.nested;
        if(child>=packet[h+3+2*j]) return;
        dst=packet[h+4+2*j]+child*(resident?2:p.stride);
    }
    uint result[8]={0,0,0,0,0,0,0,0};
    uint src=p.input+index*p.stride;
    uint fields=p.stride-uint(t==10 || t==11 || t==13);
    bool valid=true;
    for(uint k=0;k<fields;++k)
    {
        result[k]=data[src+k];
        if(t==11 && k==2) valid=valid && result[k]<6;
        else valid=valid && isfinite(asfloat(result[k]));
    }
    if(t==5)
    {
        float4 actor=asfloat(uint4(result[0],result[1],result[2],result[3]));
        float3 pos=asfloat(uint3(result[4],result[5],result[6]));
        float4 q=product(actor,quatAt(h+3));
        precise float3 x=rotate(actor,xyzAt(h+7))+pos;
        valid=valid && abs(length(actor)-1.0)<0.001 && all(isfinite(q)) && all(isfinite(x));
        result[0]=asuint(q.x); result[1]=asuint(q.y); result[2]=asuint(q.z); result[3]=asuint(q.w);
        result[4]=asuint(x.x); result[5]=asuint(x.y); result[6]=asuint(x.z);
    }
    if(t==8 || t==9)
    {
        float3 v=asfloat(uint3(result[0],result[1],result[2]));
        if(t==8) v*=asfloat(packet[h+3+j]);
        else
        {
            uint a=h+3+7*j;
            float4 q=resident?asfloat(bank[base+12*j+3]):quatAt(a);
            v=rotate(q,xyzAt(a+4)*rotateInv(q,v));
        }
        valid=valid && all(isfinite(v));
        result[0]=asuint(v.x); result[1]=asuint(v.y); result[2]=asuint(v.z);
    }
    if(p.stage==0)
    {
        if(!valid) InterlockedOr(packet[0],1u<<26);
    }
    else if(!resident)
    {
        for(uint k=0;k<p.stride;++k) packet[dst+k]=result[k];
    }
    else if(t<5)
    {
        uint at=base+2*j;
        // Exactly one invocation per committed tree. A later queued
        // kinematic update can consume this mask without a host fence.
        if(t<2 && j==0) bank[packet[h+3]+10].w|=1u<<t;
        if(t==0) bank[at].w=result[0];
        if(t==1) bank[at].y=result[0];
        if(t==2) bank[at+1].x=result[0];
        if(t==3) bank[at+1].z=result[0];
        if(t==4) bank[at+1].y=result[0];
    }
    else if(t==5)
    {
        bank[base+10].w|=1u;
        bank[base+3]=uint4(result[0],result[1],result[2],result[3]);
        bank[base+2].xyz=uint3(result[4],result[5],result[6]);
    }
    else if(t<10)
    {
        if(t<8) bank[base+10].w|=2u;
        uint row=t==6?5:t==7?4:t==8?10:11;
        bank[base+12*j+row].xyz=uint3(result[0],result[1],result[2]);
    }
    else if(t==10 || t==12)
    {
        uint row=packet[h+3+j];
        bank[row]=uint4(result[0],result[1],result[2],result[3]);
        if(t==10) bank[row+2]=uint4(result[6],result[4],result[5],0);
    }
    else if(t==11)
        bank[dst]=uint4(result[1],asuint(float(result[2])),0,result[0]);
    else
    {
        bank[dst]=uint4(result[0],result[1],result[2],result[4]);
        bank[dst+1]=uint4(result[3],result[5],result[6],0);
    }
}
