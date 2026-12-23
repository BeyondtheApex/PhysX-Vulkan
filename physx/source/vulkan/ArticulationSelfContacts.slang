// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_JOINTS
#define ARTICULATION_SELF_CONTACTS
#include "ArticulationMath.slangh"
#include "ArticulationContactRows.slangh"

// Reuse one word in each link's idle DFS frame to reverse a path.
// The two paths are walked serially by the tree owner. No fixed-size
// path bitmap, subgroup ballot or link-count dependent local array.
Pair follow(uint ancestor,uint end,Pair dv)
{
    uint i=end;
    while(i!=ancestor)
    {
        uint parent=links[i].parent;
        scratch[traversalBase(parent)+1].x=i;
        i=parent;
    }
    while(i!=end)
    {
        i=scratch[traversalBase(i)+1].x;
        Link l=links[i];
        dv.bottom+=orderedCross(dv.top,offsetOfLink(i,l));
        float3 rhs=projectedRhs(l,dv,read3(solverBase(i)+4));
        dv=jointVelocity(l,rhs,dv);
    }
    return dv;
}

Pair deferTo(uint i,uint ancestor,Pair z)
{
    while(i!=ancestor)
    {
        Link l=links[i];
        float3 q;
        z=parentImpulse(i,l,z,q);
        uint at=solverBase(i)+4;
        put(at,float4(read3(at)+q,0));
        i=l.parent;
    }
    return z;
}

[numthreads(64,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint active=p.flags>>8;
    if(lane>=active) return;
    uint tree=group.x*active+lane+group.y*p.rowSize;
    if(tree>=p.trees) return;
    uint status;
    InterlockedOr(scratch[0].x,0,status);
    if(status!=0) return;
    uint root=scratch[treeBase(tree)].x;
    uint stack=traversalBase(root);
    if(partitionPending(root) || scratch[stack].w>=2) { fail(512); return; }
    uint2 span=scratch[staticRange((p.patchCount!=0?p.links:0)+tree)].xy;
    if(span.x==span.y) return;
    Pair deferred=readPair(solverBase(root));
    Matrix inv=readMatrix(inverseBase(tree));
    for(uint j=span.x;j<span.y;++j)
    {
        uint2 ids=scratch[contactBase(j)].xy-p.bodies;
        uint a=ids.x,b=ids.y;
        while(a!=b)
        {
            if(a>b) a=links[a].parent;
            else b=links[b].parent;
        }
        uint common=a;
        Pair v=follow(root,common,multiplySpatial(inv,neg(deferred)));
        Pair va=addPair(readPair(accelBase(ids.x)+4),follow(common,ids.x,v));
        Pair vb=addPair(readPair(accelBase(ids.y)+4),follow(common,ids.y,v));
        ContactState s=solveContact(j,va,vb,displacement(ids.x),displacement(ids.y),
                                    float2(1),(p.flags&4)!=0,(p.flags&8)==0,false);
        Pair za=deferTo(ids.x,common,s.imp0);
        Pair zb=deferTo(ids.y,common,s.imp1);
        deferred=addPair(deferred,deferTo(common,root,addPair(za,zb)));
    }
    storePair(solverBase(root),deferred);
    scratch[stack].z=1;
}
