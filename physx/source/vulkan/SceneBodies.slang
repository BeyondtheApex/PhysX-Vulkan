// SPDX-License-Identifier: Apache-2.0
struct Params
{
    uint capacity,start,total,retired;
    uint retireBase,stage,rowSize,reportCount,inactiveBase;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> scene;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> packet;

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint id=tid.x+p.rowSize*tid.y;
    if(p.stage==0)
    {
        if(id>=p.retired) return;
        uint node=packet[p.retireBase+(id>>2)][id&3];
        if(node>=p.capacity) return;
        // A removed node can be recycled before this submission. Clear
        // it in a separate dispatch, before the new owner's first upload.
        for(uint j=0;j<14;++j) scene[node*14+j]=0;
        return;
    }
    if(p.stage==1)
    {
        if(id>=p.total) return;
        uint slot=p.capacity*17+id*2;
        uint4 header=packet[id*2];
        scene[slot]=uint4(header.x,0,header.z,0);
        scene[slot+1]=packet[id*2+1];
        if(id<p.start) return;
        uint offset=header.w;
        for(uint mask=header.y;mask!=0;mask&=mask-1)
            scene[header.x*14+firstbitlow(mask)]=packet[offset++];
        return;
    }
    uint activeCount=p.total-p.start;
    uint node;
    if(id<activeCount) node=scene[p.capacity*17+(id+p.start)*2].x;
    else
    {
        if(id>=p.reportCount) return;
        uint index=id-activeCount;
        node=packet[p.inactiveBase+(index>>2)][index&3];
    }
    if(id<p.reportCount)
    {
        uint src=p.capacity*14+node*3;
        uint dst=activeCount*7+id*2;
        bool dynamicSlot=id<activeCount || scene[src].x==0xffffffffu;
        packet[dst]=dynamicSlot ? scene[src+1] : uint4(0);
        packet[dst+1]=dynamicSlot ? scene[src+2] : uint4(0);
    }
    if(id>=activeCount) return;
    uint b=node*14,outBase=id*7;
    packet[outBase]=scene[b];
    packet[outBase+1]=scene[b+1];
    packet[outBase+2]=scene[b+4];
    packet[outBase+3]=scene[b+5];
    packet[outBase+4]=scene[b+7];
    packet[outBase+5]=scene[b+8];
    packet[outBase+6]=uint4(scene[b+6].y,scene[b+11].y,0,0);
}
