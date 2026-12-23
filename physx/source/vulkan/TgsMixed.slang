// SPDX-License-Identifier: Apache-2.0
// A physical slab has at most one writer for a given dynamic body in
// each partition, across rigid contacts, joints and extended contacts.
// Reuse the rigid solver's output ownership table after validation.
struct Params
{
    uint total,start,slabs,headers;
    uint averageBase,ring,phase,partition;
    uint rigidFirst,rigidCount,extFirst,extCount;
    uint rowSize;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> stream;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> scratch;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> refs;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
static const uint unused=0xffffffffu;
static const uint badMixed=524288u;
void claim(uint id,uint slab)
{
    if(id<p.start) return;
    uint slot=(id-p.start)*p.slabs+slab;
    uint old;
    InterlockedExchange(refs[slot],p.partition,old);
    if(old==p.partition) InterlockedOr(status[0],2048u);
}

[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.rowSize;
    if(p.phase==5)
    {
        // This descriptor reads TgsBodyData instead of rigid rows.
        // A dynamic joint has at most one rigid end. Each lane owns
        // its snapshot, so link-only partitions need no extra storage.
        if(i>=p.extFirst || scratch[0].x!=0) return;
        uint h=p.headers+i*9;
        uint4 ids=scratch[h];
        uint rigid=min(ids.x,ids.y);
        if((ids.w&0x80000000u)!=0 && rigid!=0 && rigid<p.total)
            scratch[h+7]=stream[12*rigid+2];
        return;
    }
    if(p.phase==4)
    {
        // Latch errors in both owners before either publishes results.
        if(i==0)
        {
            uint a=scratch[0].x,b=status[0];
            if(a!=0) status[0]=b|badMixed;
            if(b!=0) scratch[0].x=a|16384u;
        }
        return;
    }
    if(p.phase==1)
    {
        uint error;
        InterlockedOr(status[0],0,error);
        if(error!=0 || scratch[0].x!=0) return;
        if(i<p.rigidCount)
        {
            uint3 ids=stream[(p.rigidFirst+i)*8].xyz;
            if(ids.x==unused) return;
            if(ids.x>=p.total || ids.y>=p.total || ids.z>=p.slabs)
            { InterlockedOr(status[0],badMixed); return; }
            claim(ids.x,ids.z);
            claim(ids.y,ids.z);
        }
        else if(i-p.rigidCount<p.extCount)
        {
            uint h=p.headers+(p.extFirst+i-p.rigidCount)*9;
            if(scratch[h+1].w==0) return;
            uint3 ids=scratch[h].xyz;
            uint side=uint(ids.x>=p.total);
            uint id=ids[side];
            if(ids.z>=p.slabs) { InterlockedOr(status[0],badMixed); return; }
            if(id==0 || id>=p.total) return;
            if((id<p.start)!=((scratch[h+2].w&(1u<<side))!=0))
            { InterlockedOr(status[0],badMixed); return; }
            claim(id,ids.z);
        }
        return;
    }
    if(i>=(p.total-p.start)*p.slabs) return;
    if(p.phase==0) { refs[i]=unused; return; }
    uint owner=1+p.averageBase/3+i;
    if(p.phase==3) { refs[i]=status[owner]; return; }
    if(refs[i]==unused) { status[owner]=unused; return; }
    // Compute the successor over the union of both streams. Each owner
    // uses that one packed slot in place, already in final reduction order.
    uint slab=i%p.slabs;
    uint first=i-slab+slab/p.ring*p.ring;
    uint end=min(first+p.ring,i-slab+p.slabs);
    uint next=i;
    do { next=next+1==end?first:next+1; }
    while(next!=i && refs[next]==unused);
    status[owner]=p.averageBase+96*(next/32)+next%32;
}
