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
    if(scratch[stack].w>=2) { fail(512); return; }
    uint count=0,last=0;
    for(uint s=span.x;s<end;++s)
    {
        uint at=slabBase(s);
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
    // The traversal stack is transient between sweeps. Its first
    // vector (DFS links, dirty flag and pose phase) remains live.
    scratch[stack+1]=uint4(count,last,0,0);
}

void consume(uint4 t,uint4 span)
{
    uint root=t.x,stack=traversalBase(root);
    uint2 info=scratch[stack+1].xy;
    if(info.x==0) return;
    float scale=1.0/float(span.z!=0?span.z:info.x);
    uint last=root+info.y;
    for(uint i=root;i<=last;++i)
        spatial(traversalBase(i)+3,float3(0),float3(0));

    // Keep producer order, including repeated links across slabs.
    // A pair within a single slab shares the same mass split.
    for(uint s=span.x;s<span.x+span.y;++s)
    {
        uint at=slabBase(s);
        uint2 ids=impulses[at].xy;
        if(all(ids==unused)) continue;
        [unroll] for(uint k=0;k<2;++k)
        {
            if(ids[k]==unused) continue;
            uint src=at+1+2*k,dst=traversalBase(root+ids[k])+3;
            Pair z=pairOf(asfloat(impulses[src].xyz),asfloat(impulses[src+1].xyz));
            Pair sum=accumulate(readPair(dst),z,scale);
            spatial(dst,sum.top,sum.bottom);
            impulses[src]=0;
            impulses[src+1]=0;
        }
        impulses[at]=uint4(unused,unused,0,0);
    }

    // Every parent precedes its children. Projection updates deferred
    // joint impulses, but only transmitted Z reaches the parent. Keep
    // all earlier internal and external contributions until the flush.
    for(uint i=last;i>root;--i)
    {
        Link l=links[i];
        uint state=solverBase(i),up=traversalBase(l.parent)+3;
        Pair z=readPair(traversalBase(i)+3);
        float3 q;
        Pair parent=addPair(readPair(up),parentImpulse(i,l,z,q));
        Pair sum=addPair(readPair(state),z);
        spatial(up,parent.top,parent.bottom);
        spatial(state,sum.top,sum.bottom);
        put(state+4,float4(read3(state+4)+q,0));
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
