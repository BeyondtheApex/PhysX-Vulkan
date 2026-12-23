// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_CONTACT_SOLVE
#include "ArticulationMath.slangh"

// Serial within each patch. Different patches share only read-only
// velocities. The contact owner later reduces the outgoing impulses.
#include "ArticulationContactRows.slangh"

// A work item owns exactly one result. A routed link also owns one
// slot in the tree's impulse span. Two ends of self contact share it.
static const uint unused=0xffffffffu;
uint taskBase(uint i) { return 4*p.bodies+i; }
uint resultBase(uint i) { return taskBase(p.patches)+8*i; }
uint ownerBase(uint i) { return resultBase(p.patches)+i; }
uint slotBase(uint i) { return p.trees+5*i; }
Pair contactMotion(uint id,bool delta)
{
    if(id==0 || (delta && p.tgs==0)) return (Pair)0;
    if(id<p.bodies)
    {
        uint at=4*id+(delta?2:0);
        return pairOf(asfloat(work[at].xyz),asfloat(work[at+1].xyz));
    }
    uint at=outputBase(id-p.bodies)+(delta?2*p.links:0);
    return pairOf(read3(at+p.links),read3(at));
}
bool finitePair(Pair v) { return all(isfinite(v.top)) && all(isfinite(v.bottom)); }
bool claim(uint i,uint id,uint slot)
{
    if(id<p.bodies) return slot==unused;
    if(slot>=p.slabs) return false;
    uint a=links[id-p.bodies].tree;
    uint4 span=slots.Load4(16*a);
    if(span.x>slot || slot-span.x>=span.y || span.y>p.slabs-span.x) return false;
    uint old;
    // A reader may reuse a currently occupied slot. The propagation
    // pass must drain it before the next writer can claim that slot.
    if(p.phase==41) InterlockedCompareExchange(work[ownerBase(slot)].y,unused,i,old);
    else
    {
        if(any(slots.Load2(16*slotBase(slot))!=unused)) return false;
        InterlockedCompareExchange(work[ownerBase(slot)].x,unused,i,old);
    }
    return old==unused;
}
uint localLink(uint id)
{
    uint index=id-p.bodies;
    return index-scratch[treeBase(links[index].tree)].x;
}
void emit(uint slot,uint id,uint side,Pair z)
{
    uint at=slotBase(slot);
    slots.Store(16*at+4*side,localLink(id));
    slots.Store4(16*(at+1+2*side),asuint(float4(z.top,0)));
    slots.Store4(16*(at+2+2*side),asuint(float4(z.bottom,0)));
}

// The marking descriptor uses the same word-major layout as TgsContacts.
// Unlike impulse slots, a physical slab counts only once per tree or body,
// even across multiple partitions or a two-ended self contact.
uint actor(uint id,uint kinematic)
{
    if(id>=p.bodies) return p.bodies+links[id-p.bodies].tree;
    return (id==0 || kinematic!=0)?unused:id;
}
uint countBase(uint index) { return ownerBase(p.slabs)+index; }
void updateReferences(uint index)
{
    uint stride=p.bodies+p.trees,words=1+(p.groups-1)/32;
    // The rigid reduction counts the entire last word. Reject dirty
    // padding in imported masks before either consumer sees it.
    if(p.phase==35 && (p.flags&2)!=0 && (p.groups&31)!=0 && index<stride)
    {
        uint tail=slots.Load(4*((words-1)*stride+index));
        if((tail>>(p.groups&31))!=0) { fail(16384); return; }
    }
    if(p.phase==36)
    {
        if(index<words*stride) slots.Store(index*4,0);
        return;
    }
    if(p.phase==38)
    {
        if(index>=stride) return;
        uint count=0;
        for(uint word=0;word<words;++word)
        {
            uint bits=slots.Load(4*(word*stride+index));
            count+=countbits(bits);
        }
        work[countBase(index)]=uint4(max(1u,count),0,0,0);
        return;
    }
    // The final dispatch uses the regular impulse descriptor again.
    if(p.phase==39 && p.slabs!=0 && index<p.trees)
    {
        uint at=16*index;
        uint capacity=slots.Load(at+4);
        slots.Store(at+8,capacity!=0?work[countBase(p.bodies+index)].x:0);
    }
    if(index>=p.patchCount) return;
    uint h=contactBase(index);
    if(scratch[h+1].w==0) return;
    uint4 ids=scratch[h];
    if(p.phase==35)
    {
        if(ids.z>=p.groups) { fail(16384); return; }
        Pair a=contactMotion(ids.x,false),b=contactMotion(ids.y,false);
        Pair da=contactMotion(ids.x,true),db=contactMotion(ids.y,true);
        if(!finitePair(a) || !finitePair(b) || !finitePair(da) || !finitePair(db))
        { fail(16384); return; }
        scratch[h+2].z=0;
        solveContact(index,a,b,da,db,float2(1),(p.flags&1)!=0,false,true);
        return;
    }
    if(p.phase==37 && scratch[h+2].z==0) return;
    uint mask=scratch[h+2].w;
    uint2 objects=uint2(actor(ids.x,mask&1),actor(ids.y,mask&2));
    if(p.phase==37)
    {
        uint bit=1u<<(ids.z&31),offset=(ids.z>>5)*stride;
        if(objects.x!=unused) slots.InterlockedOr(4*(offset+objects.x),bit);
        if(objects.y!=unused && objects.y!=objects.x) slots.InterlockedOr(4*(offset+objects.y),bit);
        return;
    }
    uint2 refs=uint2(1);
    if(objects.x!=unused) refs.x=work[countBase(objects.x)].x;
    if(objects.y!=unused) refs.y=work[countBase(objects.y)].x;
    work[taskBase(index)].xy=refs;
}

// Frame-local dense tables. A self contact writes both impulses to
// one tree/slab, while a cross-tree pair owns two distinct slots.
// References are replaced by active counts before the first solve.
void initializeSlots(uint i)
{
    if(i<p.trees) slots.Store4(16*i,uint4(i*p.groups,p.groups,0,0));
    if(i<p.slabs)
    {
        uint at=16*slotBase(i);
        slots.Store4(at,uint4(unused));
        [unroll] for(uint j=1;j<5;++j) slots.Store4(at+16*j,uint4(0));
    }
    if(i>=p.patchCount) return;
    uint h=contactBase(i);
    uint2 owners=uint2(unused);
    if(scratch[h+1].w!=0)
    {
        uint3 ids=scratch[h].xyz;
        if(ids.z>=p.groups) { fail(16384); return; }
        if(ids.x>=p.bodies) owners.x=links[ids.x-p.bodies].tree*p.groups+ids.z;
        if(ids.y>=p.bodies) owners.y=links[ids.y-p.bodies].tree*p.groups+ids.z;
    }
    work[taskBase(i)]=uint4(1,1,owners);
}

[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint index=tid.x+tid.y*p.rowSize;
    if(p.phase==32)
    {
        if(index<p.slabs) work[ownerBase(index)]=uint4(unused);
        return;
    }
    if((p.phase<35 || p.phase==41) && index>=p.patchCount) return;
    uint status;
    InterlockedOr(scratch[0].x,0,status);
    if(status!=0) return;
    if(p.phase==42) { initializeSlots(index); return; }
    if(p.phase==40)
    {
        if(index>=p.slabs) return;
        uint at=16*slotBase(index);
        if((p.flags&1)!=0 && any(slots.Load2(at)!=unused)) { fail(8192); return; }
        work[ownerBase(index)]=uint4(unused);
        slots.Store2(at+8,uint2(unused));
        return;
    }
    if(p.phase>=35 && p.phase<=39) { updateReferences(index); return; }
    uint i=p.firstPatch+index,h=contactBase(i),dst=resultBase(i);
    if(scratch[h+1].w==0)
    {
        if(p.phase==34) for(uint j=0;j<8;++j) work[dst+j]=0;
        return;
    }
    uint2 ids=scratch[h].xy;
    uint4 task=work[taskBase(i)];
    if(p.phase==41)
    {
        bool self=false;
        if(min(ids.x,ids.y)>=p.bodies) self=links[ids.x-p.bodies].tree==links[ids.y-p.bodies].tree;
        if(!claim(i,ids.x,task.z)) { fail(8192); return; }
        if(self)
        {
            if(task.z!=task.w || task.x!=task.y) { fail(8192); return; }
        }
        else if(!claim(i,ids.y,task.w)) { fail(8192); return; }
        if(ids.x>=p.bodies) slots.Store(16*slotBase(task.z)+8,localLink(ids.x));
        if(ids.y>=p.bodies) slots.Store(16*slotBase(task.w)+(self?12:8),localLink(ids.y));
        return;
    }
    bool route=(p.flags&4)!=0;
    Pair a=contactMotion(ids.x,false),b=contactMotion(ids.y,false);
    Pair da=contactMotion(ids.x,true),db=contactMotion(ids.y,true);
    if((p.flags&8)!=0)
    {
        uint mask=scratch[h+2].w;
        uint side=uint(ids.x>=p.bodies);
        uint id=ids[side];
        if(id!=0 && id<p.bodies && (mask&(1u<<side))==0)
        {
            uint at=dst+side*2;
            Pair v=pairOf(asfloat(work[at].xyz),asfloat(work[at+1].xyz));
            Pair d=pairOf(asfloat(work[at+4].xyz),asfloat(work[at+5].xyz));
            if(side==0) { a=v; da=d; }
            else { b=v; db=d; }
        }
    }
    if(p.phase==33)
    {
        if(any(task.xy==0) || !finitePair(a) || !finitePair(b) || !finitePair(da) || !finitePair(db))
        { fail(16384); return; }
        if(!route) return;
        bool self=false;
        if(min(ids.x,ids.y)>=p.bodies) self=links[ids.x-p.bodies].tree==links[ids.y-p.bodies].tree;
        if(!claim(i,ids.x,task.z)) { fail(8192); return; }
        if(self)
        {
            if(task.z!=task.w || task.x!=task.y) fail(8192);
        }
        else if(!claim(i,ids.y,task.w)) fail(8192);
        return;
    }
    ContactState s=solveContact(i,a,b,da,db,float2(task.xy),(p.flags&1)!=0,(p.flags&2)!=0,false);
    if(!finitePair(s.v0) || !finitePair(s.v1) || !finitePair(s.imp0) || !finitePair(s.imp1))
    { fail(8); return; }
    work[dst]=asuint(float4(s.v0.top,0));
    work[dst+1]=asuint(float4(s.v0.bottom,0));
    work[dst+2]=asuint(float4(s.v1.top,0));
    work[dst+3]=asuint(float4(s.v1.bottom,0));
    work[dst+4]=asuint(float4(s.imp0.top,0));
    work[dst+5]=asuint(float4(s.imp0.bottom,0));
    work[dst+6]=asuint(float4(s.imp1.top,0));
    work[dst+7]=asuint(float4(s.imp1.bottom,0));
    if(!route) return;
    if(ids.x>=p.bodies) emit(task.z,ids.x,0,s.imp0);
    if(ids.y>=p.bodies) emit(task.w,ids.y,task.z==task.w?1:0,s.imp1);
}
