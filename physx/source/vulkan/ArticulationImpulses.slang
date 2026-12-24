// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_IMPULSES
#include "ArticulationMath.slangh"

static const uint unused=0xffffffffu;
uint slabBase(uint s) { return p.trees+5*s; }

// The producer may be a different GPU pass. In particular, checking
// each span independently would not prevent two malformed spans from
// clearing the same slab. Validate the complete partition first.
void validate(uint a,uint4 t,uint4 span)
{
    uint end=a+1==p.trees?p.slabs:impulses[a+1].x;
    if((a==0 && span.x!=0) || span.x>end || end>p.slabs ||
       span.y!=end-span.x || span.z>span.y || span.w!=0)
    { fail(8192); return; }
    uint stack=traversalBase(t.x);
    bool partial=(p.flags&1)!=0;
    if(scratch[stack].w>=2 || (partial && scratch[stack].z==1)) { fail(512); return; }
    uint count=0,last=0,requests=0;
    for(uint s=span.x;s<end;++s)
    {
        uint at=slabBase(s);
        if(partial)
        {
            uint2 next=impulses[at].zw;
            [unroll] for(uint k=0;k<2;++k)
            {
                if(next[k]==unused) continue;
                if(next[k]>=t.y) { fail(8192); return; }
                ++requests;
                last=max(last,next[k]);
            }
        }
        uint2 ids=impulses[at].xy;
        if(all(ids==unused)) continue;
        if(ids.x==ids.y) { fail(8192); return; }
        ++count;
        [unroll] for(uint k=0;k<2;++k)
        {
            if(ids[k]==unused) continue;
            if(ids[k]>=t.y || !all(isfinite(asfloat(impulses[at+1+2*k].xyz))) ||
                              !all(isfinite(asfloat(impulses[at+2+2*k].xyz))))
            { fail(8192); return; }
            last=max(last,ids[k]);
        }
    }
    // Outstanding slots survive skipped partitions. A producer must
    // not clear or replace them with a shorter list in the meantime.
    if((scratch[stack].z&skippedSlabs)!=0 && count!=scratch[stack+2].x)
    { fail(8192); return; }
    scratch[stack+1]=uint4(count,last,requests,0);
}

// A tree's active frontier consists of the previous holding link,
// the current impulse endpoints and the next partition's readers.
// Fuse LCA discovery with the reverse sweep. The last remaining
// marked node is their lowest common ancestor. Parent indices decrease,
// so this needs neither per-link path masks nor a subgroup scan.
static const uint incoming=1,reader=2,path=4;
void mark(uint i,uint mask,inout uint remaining)
{
    uint at=traversalBase(i)+2;
    uint bits=scratch[at].w;
    remaining+=uint(bits==0);
    scratch[at].w=bits|mask;
}

// Walk just the marked downward paths. The solver reads transient
// velocities, while the next flush still needs the original velocities
// and every deferred joint impulse. TGS displacements remain unchanged.
void preview(uint common,uint last)
{
    Pair z=readPair(traversalBase(common)+3);
    Pair initial=combinedVelocity(common,pairOf(-z.top,-z.bottom));
    for(uint i=common;i<=last;++i)
    {
        uint at=traversalBase(i);
        uint bits=scratch[at+2].w;
        if((bits&(reader|path))==0) continue;
        Pair dv=initial;
        if(i!=common)
        {
            Link l=links[i];
            // The SDK partition velocity kernel rounds the omega x r
            // products in this order. Negating r and swapping the arguments
            // changes which product is rounded before the fused subtraction.
            dv=readPair(traversalBase(l.parent)+1);
            dv.bottom+=orderedCross(dv.top,offsetOfLink(i,l));
            float3 rhs=projectedRhs(l,dv,read3(solverBase(i)+4));
            dv=jointVelocity(l,rhs,dv);
        }
        if((bits&path)!=0) spatial(at+1,dv.top,dv.bottom);
        if((bits&reader)!=0)
        {
            Pair v=addPair(readPair(accelBase(i)+4),dv);
            put(outputBase(i),float4(v.bottom,0));
            put(outputBase(i)+p.links,float4(v.top,0));
        }
    }
}

void consume(uint4 t,uint4 span)
{
    uint root=t.x,stack=traversalBase(root);
    uint3 info=scratch[stack+1].xyz;
    uint dirty=scratch[stack].z&~skippedSlabs;
    bool partial=(p.flags&1)!=0;
    // A skipped partition must not consume outstanding solver slots.
    if(partial && info.z==0)
    {
        if(info.x!=0)
        {
            scratch[stack].z=dirty|skippedSlabs;
            scratch[stack+2].x=info.x;
        }
        return;
    }
    if(!partial && info.x==0 && dirty<2) return;
    uint staged=dirty&stagedImpulses;
    dirty&=~stagedImpulses;
    float scale=1.0/float(span.z!=0?span.z:max(1u,info.x));
    uint last=root+info.y;
    uint held=dirty>=2?root+(dirty-2):unused;
    if(held!=unused) last=max(last,held);
    // Partial propagation follows only the rigid partition paths.
    // Keep other links' particle impulses until their paths are visited,
    // and include any remaining particle-only links in the terminal sweep.
    if(staged!=0 && !partial) last=root+t.y-1;
    uint remaining=0;
    for(uint i=root;i<=last;++i)
    {
        uint at=traversalBase(i);
        scratch[at+2].w=0;
        if(staged==0 && i!=held) spatial(at+3,float3(0),float3(0));
        if(staged!=0 && !partial)
        {
            Pair z=readPair(at+3);
            if(any(z.top!=0) || any(z.bottom!=0)) mark(i,incoming,remaining);
        }
    }
    if(held!=unused) mark(held,incoming,remaining);
    // Keep producer order, including repeated links across slabs.
    // A pair within a single slab shares the same mass split.
    for(uint s=span.x;s<span.x+span.y;++s)
    {
        uint at=slabBase(s);
        uint4 ids=impulses[at];
        [unroll] for(uint k=0;k<2;++k)
        {
            if(partial && ids[k+2]!=unused) mark(root+ids[k+2],reader,remaining);
            if(ids[k]==unused) continue;
            uint i=root+ids[k];
            mark(i,incoming,remaining);
            uint src=at+1+2*k,dst=traversalBase(i)+3;
            Pair z=pairOf(asfloat(impulses[src].xyz),asfloat(impulses[src+1].xyz));
            Pair sum=accumulate(readPair(dst),z,scale);
            spatial(dst,sum.top,sum.bottom);
            impulses[src]=0;
            impulses[src+1]=0;
        }
        if(any(ids.xy!=unused)) impulses[at].xy=uint2(unused);
    }

    uint common=root;
    for(uint i=last;i>root;--i)
    {
        uint at=traversalBase(i),bits=scratch[at+2].w;
        if(bits==0) continue;
        if(partial && remaining==1) { common=i; break; }
        Link l=links[i];
        --remaining;
        uint mask=bits&incoming;
        if((bits&(reader|path))!=0) mask|=path;
        mark(l.parent,mask,remaining);
        if((bits&incoming)==0) continue;
        uint state=solverBase(i),up=traversalBase(l.parent)+3;
        Pair z=readPair(at+3);
        float3 q;
        Pair parent=addPair(readPair(up),parentImpulse(i,l,z,q));
        if(staged!=0) spatial(at+3,float3(0),float3(0));
        Pair sum=addPair(readPair(state),z);
        spatial(up,parent.top,parent.bottom);
        spatial(state,sum.top,sum.bottom);
        put(state+4,float4(read3(state+4)+q,0));
    }
    if(partial)
    {
        preview(common,last);
        // Keep Z at the holding link until a later partition or the
        // terminal sweep reaches its parent. Never consume it twice.
        if(info.x!=0 || held!=unused) scratch[stack].z=staged|(2+(common-root));
        return;
    }
    uint at=solverBase(root);
    Pair total=addPair(readPair(at),readPair(stack+3));
    spatial(at,total.top,total.bottom);
    scratch[stack].z=1;
}

[numthreads(64,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint active=p.flags>>8;
    if(lane>=active) return;
    uint a=group.x*active+lane+group.y*p.rowSize;
    if(a>=p.trees) return;
    uint status;
    InterlockedOr(scratch[0].x,0,status);
    if(status!=0) return;
    uint4 t=scratch[treeBase(a)];
    uint4 span=impulses[a];
    if(p.phase==28) validate(a,t,span);
    else consume(t,span);
}
