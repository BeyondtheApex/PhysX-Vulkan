// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_PAIRS
#include "ArticulationMath.slangh"

Pair combinedVelocity(uint common,Pair impulse)
{
    Pair v=(Pair)0;
    [unroll] for(uint j=0;j<3;++j)
    {
        Pair even,odd;
        readResponseColumns(common,j,even,odd);
        v=applyResponseColumns(v,even,odd,j,impulse);
    }
    return v;
}

Pair ascend(uint stack,uint i,uint common,inout uint depth,Pair z)
{
    while(i!=common)
    {
        Link l=links[i];
        float3 q;
        z=parentImpulse(i,l,z,q);
        scratch[stack+depth++]=uint4(asuint(q),i);
        i=l.parent;
    }
    return z;
}

Pair descend(uint stack,uint end,uint begin,Pair v)
{
    while(end>begin)
    {
        uint4 entry=scratch[stack+(--end)];
        uint i=entry.w;
        Link l=links[i];
        // The pair kernel rounds the product with the reversed cross
        // operands compared with the basis-response kernel.
        v.bottom+=orderedCross(v.top,offsetOfLink(i,l));
        float3 rhs=projectedRhs(l,v,asfloat(entry.xyz));
        // Unlike the six basis responses, this path sums the joint
        // contribution separately before adding the parent velocity.
        v=addPair(v,jointVelocity(l,rhs,(Pair)0));
    }
    return v;
}

[numthreads(128,1,1)]
void main(uint3 thread:SV_DispatchThreadID)
{
    uint id=thread.x+thread.y*p.rowSize;
    if(id>=p.pairs) return;
    uint status;
    InterlockedOr(scratch[0].x,0,status);
    if(status!=0) return;
    Request req=requests[id];
    uint a=req.ids.x,b=req.ids.y;
    uint dst=responseBase(p.links)+4*id;
    if(p.phase==7)
    {
        // Validate all slices in a separate dispatch. An invalid neighbour
        // must never write into a concurrently read path.
        if(req.ids.z>p.pathCapacity || req.ids.w>p.pathCapacity-req.ids.z) { fail(128); return; }
        if(id+1<p.pairs)
        {
            if(requests[id+1].ids.z<req.ids.z+req.ids.w) { fail(64); return; }
        }
        if(a>=p.links || b>=p.links) { fail(64); return; }
        if(links[a].tree!=links[b].tree) { fail(64); return; }
        if(!all(isfinite(req.linear0.xyz)) || !all(isfinite(req.angular0.xyz)) ||
           !all(isfinite(req.linear1.xyz)) || !all(isfinite(req.angular1.xyz))) { fail(8); return; }

        // The larger index strictly decreases until both branches meet.
        uint i=a,j=b,count=0;
        while(i!=j)
        {
            if(++count>req.ids.w) { fail(128); return; }
            if(i>j) i=links[i].parent;
            else j=links[j].parent;
        }
        scratch[dst]=uint4(i,0,0,0);
        return;
    }
    uint i=scratch[dst].x;
    uint stack=responseBase(p.links)+4*p.pairs+req.ids.z;
    uint depth=0;
    Pair z0=ascend(stack,a,i,depth,pairOf(-req.linear0.xyz,-req.angular0.xyz));
    uint mid=depth;
    Pair z1=ascend(stack,b,i,depth,pairOf(-req.linear1.xyz,-req.angular1.xyz));
    Pair v=combinedVelocity(i,pairOf(-z0.top-z1.top,-z0.bottom-z1.bottom));
    Pair dv0=descend(stack,mid,0,v);
    Pair dv1=descend(stack,depth,mid,v);
    spatial(dst,dv0.top,dv0.bottom);
    spatial(dst+2,dv1.top,dv1.bottom);
}
