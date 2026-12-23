// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_JOINTS
#include "ArticulationMath.slangh"

// The first child in the DFS list has the highest link index. It
// overwrites the parent's temporary on the reverse walk. Leaves never
// read that temporary, so a preceding sweep needs no clearing pass.
void applySubstepForces(uint4 t)
{
    uint root=t.x;
    bool fixedBase=links[root].flags.z!=0;
    for(uint index=t.y;index>0;--index)
    {
        uint i=root+index-1;
        if(i==root && fixedBase) break;
        uint stack=traversalBase(i);
        Pair children=(Pair)0;
        if(scratch[stack].x!=0xffffffffu) children=readPair(stack+3);
        Pair z=accumulate(children,readPair(base(i)+11),p.stepDt);
        uint state=solverBase(i);
        if(i==root)
        {
            storePair(state,addPair(readPair(state),z));
            break;
        }
        Link l=links[i];
        Pair transmitted=z;
        float3 deferred=read3(state+4);
        for(uint k=0;k<l.dofs;++k)
        {
            uint j=l.dof+k;
            // Round the applied impulse before subtracting S^T Z.
            precise float effort=motion[j].armatureEffort.y*p.stepDt;
            float q=effort-project(axis(j),z);
            deferred[k]+=q;
            transmitted=accumulate(transmitted,readPair(projectionBase(j)+2),q);
        }
        put(state+4,float4(deferred,0));
        if(l.parent!=root || !fixedBase)
        {
            transmitted.bottom+=orderedCross(offsetOfLink(i,l),transmitted.top);
            uint parent=traversalBase(l.parent);
            if(scratch[parent].x!=i) transmitted=addPair(readPair(parent+3),transmitted);
            storePair(parent+3,transmitted);
        }
    }
    scratch[traversalBase(root)].z=1;
}

// Publish linear and angular planes for the solver. A clean read must
// republish the velocities without applying the same impulse twice.
void flushVelocity(uint a,uint4 t,bool save)
{
    uint root=t.x;
    uint4 rootState=scratch[traversalBase(root)];
    bool dirty=rootState.z!=0;
    bool finalTgs=p.tgs!=0 && p.phase==15 && rootState.w==2;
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
                float3 rhs=projectedRhs(l,dv,read3(state+4),finalTgs);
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
            if(i==root && l.flags.z!=0)
            {
                if(!save) vel=(Pair)0;
            }
            else
            {
                vel=addPair(vel,dv);
                storePair(accelBase(i)+4,vel);
            }
        }
        if(p.phase==15) continue; // Step consumes impulses without publishing solver planes.
        uint at=outputBase(i);
        if(save) at+=2*p.links;
        put(at,float4(vel.bottom,0));
        put(at+p.links,float4(vel.top,0));
        if(p.tgs!=0)
        {
            Pair d=displacement(i);
            put(at+2*p.links,float4(d.bottom,0));
            put(at+3*p.links,float4(d.top,0));
        }
    }
    if(save)
    {
        scratch[traversalBase(root)].w=1;
        for(uint j=t.z;j<t.z+t.w;++j)
        {
            uint at=jointBase(j);
            scratch[at].w=scratch[at].y;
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
    uint state=scratch[traversalBase(t.x)].w;
    // Frozen poses allow only the final flush. A completed frame may
    // still publish its velocity planes, but cannot accept new impulses.
    if(partitionPending(t.x) || (state==2 && p.phase!=15) || (state>=3 && p.phase!=12) ||
       (state!=0 && p.phase==14)) fail(512);
    else if(p.phase==13) applySubstepForces(t);
    else flushVelocity(a,t,p.phase==14);
}
