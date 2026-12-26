// SPDX-License-Identifier: Apache-2.0
// The queue is device-local. Each level has two VkDispatchIndirectCommands
// followed by counters (see SdfLevel). All addresses below are word offsets.
struct Params
{
    uint stage,level,keys,blocks;
    uint tiles,capacity,hitCapacity,roots,countWord;
};
[[vk::push_constant]] ConstantBuffer<Params> pc;
[[vk::binding(0,0)]] StructuredBuffer<uint> atlas;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> work;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> hits;
[[vk::binding(3,0)]] StructuredBuffer<uint> pairs;

void setup(uint base,uint n,uint first)
{
    uint groups=(n+127)/128;
    uint height=max(1u,(groups+65534)/65535);
    uint width=(groups+height-1)/height;
    work[base]=width;
    work[base+1]=height;
    work[base+2]=1;
    work[base+3]=n;
    work[base+4]=(groups+127)/128;
    work[base+5]=1;
    work[base+6]=1;
    work[base+7]=first;
    // Until stage 3 publishes the level counts and clears the pad, use
    // words 8..10 and 9..11 as read-only indirect commands. At most four
    // ordinary groups: (n,1,1,0) runs n teams and disables ordinary Z.
    // Otherwise (0,width,height,1) disables team X. Every dimension
    // stays within 65535. The separate edit and scan commands are intact.
    bool cooperative=groups<=4;
    work[base+8]=cooperative ? n : 0;
    work[base+9]=cooperative ? 1 : width;
    work[base+10]=height;
    work[base+11]=cooperative ? 0 : 1;
}

groupshared uint3 tree[128];
// Exclusive offsets of hits, refining parents, and near triangles.
// Interleaved levels are separated by dispatch barriers, never by polling.
uint3 scan(uint lane,uint3 value,out uint3 total)
{
    tree[lane]=value;
    GroupMemoryBarrierWithGroupSync();
    for(uint step=1;step<128;step*=2)
    {
        uint j=(lane+1)*step*2-1;
        if(j<128) tree[j]+=tree[j-step];
        GroupMemoryBarrierWithGroupSync();
    }
    total=tree[127];
    GroupMemoryBarrierWithGroupSync();
    if(lane==0) tree[127]=0;
    GroupMemoryBarrierWithGroupSync();
    for(uint step=64;step>0;step/=2)
    {
        uint j=(lane+1)*step*2-1;
        if(j<128)
        {
            uint3 left=tree[j-step];
            tree[j-step]=tree[j];
            tree[j]+=left;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint3 rank=tree[lane];
    GroupMemoryBarrierWithGroupSync();
    return rank;
}
uint3 readCounts(uint src)
{
    return uint3(work[src],work[src+1],work[src+2]);
}
void writeCounts(uint dst,uint3 v)
{
    work[dst]=v.x;
    work[dst+1]=v.y;
    work[dst+2]=v.z;
}

[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint base=pc.level;
    if(pc.stage==0)
    {
        if(lane==0)
        {
            uint active=pc.roots;
            if(pc.countWord!=0) active=pairs[pc.countWord];
            uint err=atlas[0]|(active>pc.roots ? 256u : (active>pc.capacity ? 8u : 0u));
            work[0]=err;
            work[1]=0;
            work[2]=active;
            work[3]=0;
            setup(base,err==0 ? active : 0,0);
        }
        return;
    }
    uint count=work[base+3],groups=(count+127)/128;
    uint block=group.x+group.y*work[base];
    uint i=128*block+lane;
    uint3 total;
    if(pc.stage==1)
    {
        if(block>=groups) return;
        uint flag=112+12*i+11;
        uint v=0;
        if(i<count) v=work[flag];
        uint3 rank=scan(lane,uint3((v>>1)&1,(v>>2)&1,v&1),total);
        if(lane==0) writeCounts(pc.blocks+3*block,total);
        // The exclusive local ranks are at most 127.
        if(i<count) work[flag]=v|(rank.x<<8)|(rank.y<<16)|(rank.z<<24);
        return;
    }
    if(pc.stage==2)
    {
        uint addr=pc.blocks+3*i;
        uint3 v=0;
        if(i<groups) v=readCounts(addr);
        uint3 rank=scan(lane,v,total);
        if(i<groups) writeCounts(addr,rank);
        if(lane==0) writeCounts(pc.tiles+3*block,total);
        return;
    }
    if(pc.stage==3)
    {
        uint3 carry=0;
        uint tiles=(groups+127)/128;
        for(uint tile=0;tile<tiles;tile+=128)
        {
            uint k=tile+lane,addr=pc.tiles+3*k;
            uint3 v=0;
            if(k<tiles) v=readCounts(addr);
            uint3 rank=carry+scan(lane,v,total);
            if(k<tiles) writeCounts(addr,rank);
            carry+=total;
        }
        if(lane==0)
        {
            uint end=work[base+7]+carry.x,children=4*carry.y;
            bool last=base==4+8*12;
            uint error=work[0]|atlas[0];
            if(children>pc.capacity) error|=8;
            if(end>pc.hitCapacity) error|=16;
            if(last && children!=0) error|=32;
            work[0]=error;
            work[2]=max(work[2],children);
            work[3]=max(work[3],end);
            work[base+8]=carry.x;
            work[base+9]=children;
            work[base+10]=carry.z;
            work[base+11]=0;
            // Running out of contact space does not prevent the remaining
            // traversal. Count the entire demand before a single hit retry.
            if(last) work[1]=error==0 ? end : 0;
            else setup(base+12,(error&~16u)==0 ? children : 0,end);
        }
        return;
    }
    if(i>=count || (work[0]&~16u)!=0) return;
    uint src=112+12*i,flags=work[src+11];
    if((flags&6)==0) return;
    uint3 offset=readCounts(pc.blocks+3*block)+readCounts(pc.tiles+3*(block/128));
    if((flags&2)!=0 && work[0]==0)
    {
        uint dst=12*(work[base+7]+offset.x+((flags>>8)&127));
        for(uint j=0;j<11;j++) hits[dst+j]=work[src+j];

        uint ordinal=offset.z+(flags>>24);
        if(pc.countWord!=0)
        {
            // Scene roots (and thus children) are ordered by direction.
            // Recover the prefix at its first task, even if every preceding
            // near triangle for this direction missed the final SDF test.
            uint pair=work[src+3],lo=0,hi=i;
            while(lo<hi)
            {
                uint mid=(lo+hi)>>1;
                if(work[112+12*mid+3]<pair) lo=mid+1;
                else hi=mid;
            }
            uint b=lo/128;
            ordinal-=work[pc.blocks+3*b+2]+work[pc.tiles+3*(b/128)+2]+(work[112+12*lo+11]>>24);
        }
        hits[dst+11]=(flags&7)|(ordinal<<3);
    }
    if((flags&4)!=0)
    {
        uint parent=work[src+1];
        uint sub=(((parent>>26)+1)<<26)|((parent&0x3ffffffu)<<2);
        uint dst=pc.keys+8*(offset.y+((flags>>16)&127));
        for(uint child=0;child<4;child++)
        {
            work[dst+2*child]=work[src];
            work[dst+2*child+1]=sub|child;
        }
    }
}
