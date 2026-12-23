// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_JOINTS
#include "ArticulationMath.slangh"

// Publish linear and angular planes for the solver. A clean read must
// republish the velocities without applying the same impulse twice.
void outputVelocity(uint a,uint4 t)
{
    uint root=t.x;
    bool dirty=scratch[traversalBase(root)].z!=0;
    for(uint i=root;i<root+t.y;++i)
    {
        uint state=solverBase(i),outAt=feedbackBase(i);
        Pair vel=readPair(accelBase(i)+4);
        if(dirty)
        {
            Pair dv=(Pair)0,force;
            Link l=links[i];
            if(i==root)
            {
                force=neg(readPair(state));
                if(l.flags.z==0)
                {
                    dv=multiplySpatial(readMatrix(inverseBase(a)),force);
                    storePair(state,(Pair)0);
                }
            }
            else
            {
                dv=readPair(traversalBase(l.parent)+1);
                // Match solver rounding (omega cross r), including for local axes.
                dv.bottom+=orderedCross(dv.top,offsetOfLink(i,l));
                float3 rhs=projectedRhs(l,dv,read3(state+4));
                for(uint k=0;k<l.dofs;++k)
                {
                    uint j=l.dof+k;
                    float change=inner(read3(projectionBase(j)+4),rhs);
                    float4 joint=asfloat(scratch[jointBase(j)]);
                    joint.y+=change;
                    put(jointBase(j),joint);
                    dv=accumulate(dv,axis(j),change);
                }
                scratch[state+4]=0;
                force=dv;
            }
            storePair(traversalBase(i)+1,dv);
            storePair(outAt,addPair(readPair(outAt),dv));
            storePair(outAt+2,addPair(readPair(outAt+2),force));
            // A fixed root keeps its deferred Z for reaction forces. Its
            // stored velocity is invariant, and its dirty output is zero.
            if(i==root && l.flags.z!=0) vel=(Pair)0;
            else
            {
                vel=addPair(vel,dv);
                storePair(accelBase(i)+4,vel);
            }
        }
        uint at=outputBase(i);
        put(at,float4(vel.bottom,0));
        put(at+p.links,float4(vel.top,0));
        if(p.tgs!=0)
        {
            Pair d=displacement(i);
            put(at+2*p.links,float4(d.bottom,0));
            put(at+3*p.links,float4(d.top,0));
        }
    }
    scratch[traversalBase(root)].z=0;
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
    outputVelocity(a,t);
}
