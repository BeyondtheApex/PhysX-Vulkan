// SPDX-License-Identifier: Apache-2.0
// Stable compaction of the touch and patch transitions and current contacts.
// Four channels share the scan: touch, patch, active manager, contact points.
struct Params {
    uint pairs,stage,count,rowSize;
    uint level,parent,emitReports,reserved;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> contacts;
[[vk::binding(1,0)]] StructuredBuffer<uint> status;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> packet;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> reports;
groupshared uint4 tree[128];

uint4 readSum(uint at)
{
    return uint4(packet[at],packet[at+1],packet[at+2],packet[at+3]);
}
void writeSum(uint at,uint4 v)
{
    for(uint k=0;k<4;++k) packet[at+k]=v[k];
}
void storeChange(uint index,uint slot,uint flags)
{
    packet[8+index*2]=slot;
    // Reorder PxsContactManagerOutput's packed flag bytes to
    // nbPatches / prevPatches / statusFlag / unused.
    packet[9+index*2]=((flags>>8)&255)|((flags>>16)&0xff00)|(flags&0xff0000);
}
uint4 managerState(uint i)
{
    if(p.reserved==0xffffffffu) return contacts[2+2*i];
    return contacts[p.reserved!=0 ? p.reserved+i*53 : i*6+5];
}
uint managerPoints(uint i,uint4 state)
{
    if(p.reserved==0xffffffffu) return contacts[1+2*i].w;
    return p.reserved!=0 ? state.w : contacts[i*6+4].w;
}
void scatter(uint i,uint4 base,uint split)
{
    uint k=i*6;
    uint4 event=managerState(i);
    if(event.y!=0) storeChange(base.x,i,event.x);
    if(event.z!=0) storeChange(split+base.y,i,event.x);
    uint4 meta=uint4(0,0,0,managerPoints(i,event));
    uint2 location=meta.w==0 ? uint2(0xffffffffu) : base.zw;
    writeSum(8+6*p.pairs+4*i,uint4(location,event.x,meta.w));
    if(meta.w==0) return;
    uint at=8+4*p.pairs+2*base.z;
    packet[at]=i;
    packet[at+1]=base.w;
    if(p.emitReports==0) return;
    meta=contacts[k+4];
    uint patch=4*base.z;
    uint4 material=contacts[k+3];
    reports[patch]=uint4(0x3f800000u);
    reports[patch+1]=contacts[k+2];
    reports[patch+2]=uint4(material.yxz,(meta.z<<24)|(meta.w<<16));
    reports[patch+3]=uint4(meta.x<<16,meta.y,0,0);
    for(uint j=0;j<meta.w;++j)
        reports[4*p.pairs+base.w+j]=contacts[j<2 ? k+j : 6*p.pairs+4*i+j-2];
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID,uint lane:SV_GroupIndex)
{
    uint i=tid.x+p.rowSize*tid.y;
    uint group=i/128;
    if(group*128>=p.count) return;
    uint code=status[0];
    if(code!=0) {
        if(p.stage==1 && lane==0) {
            writeSum(0,uint4(code,p.pairs,0,0));
            writeSum(4,0);
        }
        return;
    }
    if(p.stage==3) {
        // SDK offsets 44 (startContactIndex), 46 (nbContacts), 48
        // (internalFlags). The host still checks every compact offset and
        // count, including active slot identity and exact total lengths.
        if(i==0) packet[7]=0x564b4350u;
        if(i>=p.pairs) return;
        uint4 loc=readSum(8+6*p.pairs+4*i);
        if(loc.w==0) return;
        if(loc.x>=p.pairs || loc.x>=packet[4]) {
            InterlockedOr(packet[6],1u);
            return;
        }
        uint a=reports[4*loc.x+2].w;
        uint b=reports[4*loc.x+3].x;
        if(((a|b)&65535u)!=0 || ((a>>16)&255u)!=loc.w)
            InterlockedOr(packet[6],2u);
        return;
    }
    uint4 value=0;
    if(i<p.count) {
        if(p.level==0) {
            uint4 flags=managerState(i);
            uint n=managerPoints(i,flags);
            value=uint4(flags.yz,uint(n!=0),n);
        } else value=readSum(p.level+i*4);
    }
    tree[lane]=value;
    GroupMemoryBarrierWithGroupSync();
    for(uint step=1;step<128;step*=2) {
        uint right=(lane+1)*step*2-1;
        if(right<128) tree[right]+=tree[right-step];
        GroupMemoryBarrierWithGroupSync();
    }
    if(p.stage==0) {
        if(lane==0) writeSum(p.parent+group*4,tree[127]);
        return;
    }
    uint4 total=tree[127];
    GroupMemoryBarrierWithGroupSync();
    if(lane==0) {
        if(p.stage==1) {
            writeSum(0,uint4(0,p.pairs,total.x,total.x+total.y));
            writeSum(4,uint4(total.zw,0,0));
            tree[127]=0;
        } else tree[127]=readSum(p.parent+group*4);
    }
    GroupMemoryBarrierWithGroupSync();
    for(uint step=64;step!=0;step/=2) {
        uint right=(lane+1)*step*2-1;
        if(right<128) {
            uint4 left=tree[right-step];
            tree[right-step]=tree[right];
            tree[right]+=left;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if(i>=p.count) return;
    if(p.level!=0) writeSum(p.level+i*4,tree[lane]);
    else {
        uint split=total.x;
        if(p.stage!=1) split=packet[2];
        scatter(i,tree[lane],split);
    }
}
