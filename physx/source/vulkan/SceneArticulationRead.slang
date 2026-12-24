// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
struct Params
{
    uint type,capacity,stride,indices;
    uint output,status,span,nested;
    uint width,bank,items,stage;
    uint attachments;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> resident;
[[vk::binding(1,0)]] StructuredBuffer<uint> indices;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> packet;

uint word(uint src)
{
    if((src&0x80000000u)!=0) return packet[src&0x7fffffffu];
    return resident[src];
}
float3 vecAt(uint s) { return asfloat(uint3(word(s),word(s+1),word(s+2))); }
float4 quatAt(uint s) { return float4(vecAt(s),asfloat(word(s+3))); }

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
    uint query=index/max(1u,p.span);
    uint id=indices[p.indices+query];
    uint table=0;
    if(id<p.capacity) table=packet[1+id];
    if(table==0) { InterlockedOr(packet[0],1u<<24); return; }
    if(p.span==0) return;
    uint item=index-query*p.span;
    uint parent=item/p.nested;
    if(parent>=packet[table]) return;
    uint s=packet[table+1+parent];
    uint t=p.type;
    if(t==16 || t==18)
    {
        uint child=item%p.nested;
        if(child>=packet[s]) return;
        s=packet[s+1+child];
    }

    uint result[8]={0,0,0,0,0,0,0,0};
    if(t==6 || t==9)
    {
        bool staged=(s&0x80000000u)!=0;
        uint local=staged?s+7:s-p.bank;
        uint rot=staged?0:4, pos=staged?4:0;
        float4 worldQ=quatAt(s+rot),localQ=quatAt(local+rot);
        float4 q=product(worldQ,float4(-localQ.xyz,localQ.w));
        precise float3 v=rotate(worldQ,rotateInv(localQ,-vecAt(local+pos)))+vecAt(s+pos);
        result[0]=asuint(q.x); result[1]=asuint(q.y); result[2]=asuint(q.z); result[3]=asuint(q.w);
        result[4]=asuint(v.x); result[5]=asuint(v.y); result[6]=asuint(v.z);
    }
    else if(t==15)
    {
        for(uint k=0;k<4;++k) result[k]=word(s+k);
        uint lengths=s+4;
        if((s&0x80000000u)==0)
            lengths=p.attachments==0xffffffffu?s+8:p.attachments+12*word(s-4)+8;
        result[4]=word(lengths+1); result[5]=word(lengths+2); result[6]=word(lengths);
    }
    else if(t==16)
    {
        result[0]=word(s+3); result[1]=word(s); result[2]=uint(asfloat(word(s+1)));
    }
    else if(t==18)
    {
        for(uint k=0;k<7;++k) result[k]=word(s+(k==3?4:k==4?3:k));
    }
    else
    {
        for(uint k=0;k<p.stride;++k) result[k]=word(s+k+uint(t==14 && k>=3));
    }
    // A separate validation dispatch prevents a bad selection from
    // publishing even one record from another workgroup.
    for(uint k=0;k<p.stride;++k)
    {
        if(p.stage!=0) data[p.output+index*p.stride+k]=result[k];
        else if(!(t==16 && k==2) && !isfinite(asfloat(result[k]))) InterlockedOr(packet[0],1u<<26);
    }
}
