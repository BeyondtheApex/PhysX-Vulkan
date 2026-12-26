// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
struct Params
{
    uint capacity,start,total,retired;
    uint retireBase,stage,rowSize,reportCount,inactiveBase;
    uint previousSlots;
    float invDt;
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
        // Only slots validated in the preceding frame could have set an
        // index. Slot zero is the static sentinel and has no inverse.
        if(p.previousSlots==0) {
            if(id<p.capacity) scene[p.capacity*14+id*3].x=0xffffffffu;
        } else if(id+1<p.previousSlots) {
            uint prior=scene[p.capacity*17+(id+1)*2].x;
            if(prior<p.capacity) scene[p.capacity*14+prior*3].x=0xffffffffu;
        }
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
        bool preserve=(header.y&0x80000000u)!=0;
        uint b=header.x*14;
        // On transition reset the four fields except those explicitly
        // replaced by a successful Direct write. Consume the mask once.
        uint written=(header.y&(1u<<28))!=0 ? scene[b+12].w : 0;
        bool editFrame=preserve && (header.y&0x600u)!=0;
        uint4 oldQ=0,oldP=0;
        if(editFrame) { oldQ=scene[b+9]; oldP=scene[b+10]; }
        for(uint mask=header.y&0x3fffu;mask!=0;mask&=mask-1)
        {
            uint row=firstbitlow(mask),dst=header.x*14+row;
            uint4 value=packet[offset++];
            if(preserve)
            {
                if(row<2 && ((header.y&(1u<<(29+row)))==0 || (written&(1u<<row))!=0))
                    value.xyz=scene[dst].xyz;
                if(row>=12 && (written&(1u<<(row-10)))!=0) value.xyz=scene[dst].xyz;
                if(row==6) value.y=scene[dst].y; // wake counter
                if(row==11) value.y=(value.y&~31u)|(scene[dst].y&31u); // sleep flags
            }
            scene[dst]=value;
        }
        // A COM change is a change of coordinates, not an actor teleport.
        if(editFrame && (any(oldQ!=scene[b+9]) || any(oldP.xyz!=scene[b+10].xyz)))
        {
            float4 world=asfloat(scene[b+7]),local=asfloat(oldQ);
            float4 actor=product(world,float4(-local.xyz,local.w));
            precise float3 origin=rotate(world,rotateInv(local,-asfloat(oldP.xyz)))+asfloat(scene[b+8].xyz);
            scene[b+7]=asuint(product(actor,asfloat(scene[b+9])));
            scene[b+8].xyz=asuint(rotate(actor,asfloat(scene[b+10].xyz))+origin);
        }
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
        if(id<activeCount) {
            packet[dst]=scene[src+1];
            packet[dst+1]=scene[src+2];
        } else if(scene[src].x==0xffffffffu) {
            // Island deactivation zeros the public velocities after the
            // previous solve. Account for this change exactly once.
            packet[dst]=deactivationDelta(scene[node*14].xyz,p.invDt);
            packet[dst+1]=deactivationDelta(scene[node*14+1].xyz,p.invDt);
        } else {
            packet[dst]=uint4(0);
            packet[dst+1]=uint4(0);
        }
    }
    if(id>=activeCount) return;
    uint b=node*14,outBase=id*7;
    packet[outBase]=scene[b];
    packet[outBase+1]=scene[b+1];
    packet[outBase+2]=scene[b+4];
    packet[outBase+3]=scene[b+5];
    packet[outBase+4]=scene[b+7];
    packet[outBase+5]=scene[b+8];
    uint flags=scene[b+11].y;
    packet[outBase+6]=uint4(scene[b+6].y,flags,0,0);
    // One active slot owns this node. End the transient event lifetime
    // in both mirrors, retaining frozen and every non-event flag. Only
    // ordinary (host-visible) scenes dispatch this download stage.
    if((flags&30u)!=0) scene[b+11].y=flags&~30u;
}
