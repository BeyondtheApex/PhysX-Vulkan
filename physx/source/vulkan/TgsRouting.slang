// SPDX-License-Identifier: Apache-2.0
// Unordered compact manifolds -> padded solver lanes -> velocity chains.
// Each true partition is a matching. Different slabs in a combined partition
// intentionally use independent velocities even for the same rigid body.
struct Params {
    uint total, start, slabs, averageBase;
    uint width, partitions, stage, tableBase;
    uint routeBase, first, end, rowSize;
    uint stride, capacity, staticCount, staticBase;
    uint staticWidth, jobs, joints;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> source;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> refs;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> status;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> stream;

// A static contact is owned by one dynamic body. Histogram the bodies,
// scan their counts and scatter by ordinal, never by atomic arrival order.
void staticContact(uint i,uint4 ids,uint ordinal)
{
    if(p.staticCount==0 || ids.x<p.start || ids.x>=p.total || ids.y>=p.start) {
        InterlockedOr(status[0],8192u);
        return;
    }
    uint b=ids.y*8;
    if(source[ids.x*8+7].z!=0 || asfloat(source[b+2].w)!=0.0 || source[b+7].z!=uint(ids.y!=0) ||
       any(asfloat(source[b+4].xyz)!=0.0) || any(asfloat(source[b+5].xyz)!=0.0) ||
       any(asfloat(source[b+6].xyz)!=0.0)) {
        InterlockedOr(status[0],8192u);
        return;
    }
    uint key=ids.x-p.start;
    uint bodies=p.total-p.start;
    bool joint=(ids.w&0x80000000u)!=0;
    if(joint && p.joints==0) {
        InterlockedOr(status[0],131072u);
        return;
    }
    if(p.stage==0) {
        InterlockedAdd(status[p.staticBase+key],1u);
        if(joint) InterlockedAdd(status[p.staticBase+bodies+key],1u);
        return;
    }
    uint first=0;
    if(key!=0) first=status[p.staticBase+key-1];
    uint end=status[p.staticBase+key];
    uint joints=0;
    if(p.joints!=0) joints=status[p.staticBase+bodies+key];
    if(end>p.staticCount || ordinal>=(joint ? joints : end-first-joints)) {
        InterlockedOr(status[0],8192u);
        return;
    }
    uint entry=first+ordinal+(joint ? 0 : joints);
    uint lane=p.averageBase/192*32+entry;
    uint old;
    InterlockedCompareExchange(status[p.routeBase+lane*3],0u,i+1,old);
    if(old!=0) InterlockedOr(status[0],8192u);
    // One owner per slab, including the partial joint slab that overlaps
    // a contact slab. A contact owns only slabs beyond the joint list.
    else if(p.jobs!=0 && ordinal%p.staticWidth==0 && (joint || ordinal>=joints)) {
        uint job=key+first/p.staticWidth+ordinal/p.staticWidth;
        if(job>=p.jobs) InterlockedOr(status[0],8192u);
        else status[p.staticBase+bodies*(1+p.joints)+job]=entry+1;
    }
}

void scatter(uint i)
{
    uint m=p.total*8+i*7;
    uint4 ids=source[m];
    uint entry=source[m+1].x;
    if(ids.z==0xffffffffu) {
        staticContact(i,ids,entry);
        return;
    }
    if(p.stage!=0) return;
    bool fixedA=ids.x<p.start,fixedB=ids.y<p.start;
    if(ids.z>=p.partitions || (fixedA && fixedB) ||
       ((fixedA || fixedB) && (p.joints==0 || (ids.w&0x80000000u)==0)) ||
       ids.x>=p.total || ids.y>=p.total || ids.x==ids.y) {
        InterlockedOr(status[0],1024u);
        return;
    }
    uint span=p.tableBase+ids.z*2;
    if(entry>=status[span+1]) {
        InterlockedOr(status[0],1024u);
        return;
    }
    uint lane=status[span]+entry;
    uint old;
    InterlockedCompareExchange(status[p.routeBase+lane*3],0u,i+1,old);
    if(old!=0) InterlockedOr(status[0],1024u);
}

uint linkBody(uint body,uint slab,uint dst)
{
    // Joint endpoints with prescribed motion own no dynamic velocity slot.
    if(body<p.start) return dst;
    uint key=(body-p.start)*p.slabs+slab;
    uint next;
    InterlockedExchange(refs[key],dst,next);
    if(next==0xffffffffu) return p.averageBase+96*(key/32)+key%32;
    if(next<(p.end/32)*192) InterlockedOr(status[0],2048u);
    return next;
}

// The incremental partitioner maintains one circular list per 32 true
// partitions. computeRemapIndexRigidBody uses the *successor's* slab for
// the averaging destination. Preserve this permutation before FP32 reduction.
void closeRing(uint address)
{
    uint dst=status[address];
    if(dst<p.averageBase) return;
    uint key=((dst-p.averageBase)/96)*32+dst%32;
    uint slab=key%p.slabs;
    uint base=key-slab;
    uint group=32/p.width;
    uint first=slab/group*group;
    uint end=min(first+group,p.slabs);
    uint next=slab;
    do {
        next=next+1==end ? first : next+1;
    } while(next!=slab && refs[base+next]==0xffffffffu);
    key=base+next;
    status[address]=p.averageBase+96*(key/32)+key%32;
}

// Saturate malformed, unrepresentable requests. Even a saturated sum exceeds
// any legal row capacity (VkPhysicalDeviceLimits::maxStorageBufferRange/64).
uint addRows(uint a,uint b) { return a>0xffffffffu-b ? 0xffffffffu : a+b; }
uint scanItem(uint i) { return (i+1)*p.stride-1; }
uint readSum(uint i)
{
    uint index=scanItem(i);
    if(p.stage>=6) return status[p.staticBase+index];
    return stream[index*8+1].z;
}
void writeSum(uint i,uint value)
{
    uint index=scanItem(i);
    if(p.stage>=6) status[p.staticBase+index]=value;
    else stream[index*8+1].z=value;
}
groupshared uint sums[128];
void scanRows(uint i,uint local)
{
    uint count=0;
    if(i<p.end) {
        if(p.stage==3 && p.stride==1) count=stream[i*8+1].w+stream[i*8+2].x;
        else count=readSum(i);
    }
    sums[local]=count;
    GroupMemoryBarrierWithGroupSync();
    for(uint d=1;d<128;d*=2) {
        uint prev=local>=d ? sums[local-min(local,d)] : 0;
        GroupMemoryBarrierWithGroupSync();
        count=addRows(count,prev);
        sums[local]=count;
        GroupMemoryBarrierWithGroupSync();
    }
    if(i<p.end) writeSum(i,count);
}

[numthreads(128,1,1)]
void main(uint3 tid : SV_DispatchThreadID,uint local : SV_GroupIndex)
{
    uint i=p.first+tid.x+tid.y*p.rowSize;
    if(p.stage==3 || p.stage==6) {
        scanRows(i,local);
        return;
    }
    if(i>=p.end) return;
    if(p.stage==4 || p.stage==7) {
        // Group tails were scanned at the next level. Never modify them
        // while the remaining invocations read the preceding total.
        if(i>=128 && local!=127) {
            writeSum(i,addRows(readSum(i),readSum(i-local-1)));
        }
        return;
    }
    if(p.stage==5) {
        uint h=i*8;
        uint end=stream[h+1].z;
        if(i==p.end-1) {
            status[p.routeBase-1]=end;
            if(end>p.capacity) InterlockedOr(status[0],4096u);
        }
        stream[h+1].z=stream[h].x==0xffffffffu ? 0 : end-stream[h+1].w-stream[h+2].x;
        return;
    }
    uint route=p.routeBase+i*3;
    if(p.stage==2) {
        closeRing(route+1);
        closeRing(route+2);
        return;
    }
    if(p.stage==0 || p.stage==8) {
        scatter(i);
        return;
    }
    uint index=status[route];
    if(index==0) return;
    uint4 ids=source[p.total*8+(index-1)*7];
    uint slab=ids.z/p.width;
    uint dst=(i/32)*192+i%32;
    status[route+1]=linkBody(ids.x,slab,dst);
    status[route+2]=linkBody(ids.y,slab,dst+96);
}
