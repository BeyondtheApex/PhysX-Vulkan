// SPDX-License-Identifier: Apache-2.0
struct Params
{
    uint count,groups,width,stage;
    uint base,available,maxPairs,blocks;
    uint includeModified,impulseWord;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> packet;
[[vk::binding(1,0)]] StructuredBuffer<uint> reports;
[[vk::binding(2,0)]] StructuredBuffer<uint> impulses;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> result;

// Exclusive pair rank and variable payload offset. Accumulate words and
// saturate before conversion to byte offsets. No subgroup size assumption.
groupshared uint2 sums[128];
uint2 addSizes(uint2 a,uint2 b)
{
    return uint2(a.x+b.x,min(a.y+b.y,0x40000000u));
}
uint2 prefix(uint lane,uint2 v,out uint2 total)
{
    sums[lane]=v;
    GroupMemoryBarrierWithGroupSync();
    for(uint step=1;step<128;step*=2)
    {
        uint k=(lane+1)*step*2-1;
        if(k<128) sums[k]=addSizes(sums[k-step],sums[k]);
        GroupMemoryBarrierWithGroupSync();
    }
    total=sums[127];
    GroupMemoryBarrierWithGroupSync();
    if(lane==0) sums[127]=0;
    GroupMemoryBarrierWithGroupSync();
    for(uint step=64;step>0;step/=2)
    {
        uint k=(lane+1)*step*2-1;
        if(k<128)
        {
            uint2 left=sums[k-step];
            sums[k-step]=sums[k];
            sums[k]=addSizes(sums[k],left);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint2 rank=sums[lane];
    GroupMemoryBarrierWithGroupSync();
    return rank;
}

void publish(uint pairs,uint words)
{
    uint status=(pairs>p.maxPairs ? 1u : 0u)|(words>p.available ? 2u : 0u);
    if(words>=0x40000000u) status|=4u;
    packet[0]=status;
    result[p.base]=status;
    result[p.base+1]=pairs;
    result[p.base+2]=words>=0x40000000u ? 0xffffffffu : 4*words;
    result[p.base+3]=0;
}

[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    if(p.stage==4)
    {
        if(lane==0) publish(packet[1],packet[2]);
        return;
    }
    if(p.stage==1)
    {
        uint2 carry=0;
        for(uint first=0;first<p.groups;first+=128)
        {
            uint b=first+lane,word=p.blocks+2*b;
            uint2 v=0,total;
            if(b<p.groups) v=uint2(packet[word],packet[word+1]);
            uint2 offset=addSizes(carry,prefix(lane,v,total));
            if(b<p.groups) { packet[word]=offset.x; packet[word+1]=offset.y; }
            carry=addSizes(carry,total);
        }
        if(lane==0)
        {
            uint words=min(4+16*carry.x+carry.y,0x40000000u);
            packet[1]=carry.x;
            packet[2]=words;
            publish(carry.x,words);
        }
        return;
    }
    uint block=group.x+group.y*p.width;
    if(block>=p.groups) return;
    if(p.stage>=2 && packet[0]!=0) return;
    uint i=128*block+lane,j=4+16*i;
    uint counts=0,flags=0;
    if(i<p.count) { counts=packet[j+6]; flags=packet[j+7]; }
    uint n=counts&65535,k=counts>>16;
    bool modified=(flags&1)!=0,mesh=(flags&2)!=0;
    if(modified && p.includeModified==0) { n=0; k=0; }
    uint points=n*(modified ? 8 : 4),forces=n*(mesh ? 2 : 1);
    uint2 total;
    uint2 rank=prefix(lane,uint2(n!=0 ? 1 : 0,(29*k+points+forces+3)&~3u),total);
    uint word=p.blocks+2*block;
    if(p.stage==0)
    {
        if(lane==0) { packet[word]=total.x; packet[word+1]=total.y; }
        return;
    }
    if(n==0 || modified!=(p.stage==3)) return;
    rank+=uint2(packet[word],packet[word+1]);
    uint dst=p.base+4+16*rank.x;
    uint a=4+16*packet[1]+rank.y;
    uint b=a+16*k,c=b+points,d=c+forces;
    result[dst]=4*a;
    result[dst+1]=4*b;
    result[dst+2]=4*c;
    result[dst+3]=4*d;
    for(uint h=4;h<16;h++) result[dst+h]=h==7 ? (modified ? 32 : 16) : packet[j+h];
    uint patchAt=packet[j],pointAt=packet[j+1],forceAt=packet[j+2],frictionAt=packet[j+3];
    for(uint h=0;h<16*k;h++) result[p.base+a+h]=reports[patchAt+h];
    for(uint h=0;h<points;h++) result[p.base+b+h]=reports[pointAt+h];
    for(uint h=0;h<forces;h++)
    {
        uint value;
        if(mesh || modified) value=reports[forceAt+h];
        else value=impulses[p.impulseWord+forceAt+h];
        result[p.base+c+h]=value;
    }
    for(uint h=0;h<13*k;h++) result[p.base+d+h]=impulses[p.impulseWord+frictionAt+h];
}
