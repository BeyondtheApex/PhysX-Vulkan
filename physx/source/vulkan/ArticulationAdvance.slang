// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_ADVANCE
#include "Articulation.slangh"

// Only the explicit continuation path binds these inputs for writes.
// Topology, local joint axes, drives, limits and applied joint forces
// remain unchanged. Each link owns its contiguous DOF interval.
void advanceLink(uint i)
{
    uint at=stepBase(i);
    links[i].position.xyz=asfloat(scratch[at].xyz);
    links[i].rotation=asfloat(scratch[at+1]);
    links[i].angular.xyz=read3(accelBase(i)+4);
    links[i].linear.xyz=read3(accelBase(i)+5);
    links[i].externalLinear.xyz=read3(base(i)+13);
    links[i].externalAngular.xyz=read3(base(i)+14);
    controls[6*i+4]=0;
    controls[6*i+5]=0;
    uint start=links[i].dof,end=start+links[i].dofs;
    for(uint j=start;j<end;++j)
    {
        uint4 joint=scratch[jointBase(j)];
        motion[j].angularSpeed.w=asfloat(joint.y);
        controls[6*p.links+5*j+1].x=joint.w;
    }
}

// Rebuild local motion columns from the actual COM-relative joint frame.
// A frame edit must affect both the rotational axis and its moment arm.
void setupAxes(uint i)
{
    float3 offset=-asfloat(controls[6*i+2].xyz);
    float4 q=asfloat(controls[6*i+3]);
    for(uint j=links[i].dof;j<links[i].dof+links[i].dofs;++j)
    {
        uint axis=controls[6*p.links+5*j].x;
        float3 basis=0;
        basis[axis%3]=1;
        float3 u=normalize(rotate(q,basis));
        motion[j].angularSpeed.xyz=axis<3?u:float3(0);
        motion[j].linear.xyz=axis<3?orderedCross(u,offset):u;
    }
}

[numthreads(64,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint active=p.flags>>8;
    if(lane>=active) return;
    uint id=group.x*active+lane+group.y*p.rowSize;
    if(id>=(p.phase==21?p.trees:p.links)) return;
    if(p.phase==23) { setupAxes(id); return; }
    uint status;
    InterlockedOr(scratch[0].x,0,status);
    if(p.phase==21)
    {
        if(status==0)
        {
            uint root=scratch[treeBase(id)].x;
            if(root>=p.links) status=512;
            else
            {
                uint4 state=scratch[traversalBase(root)];
                if(state.w!=4 || state.y>1) status=512;
            }
            if(status!=0) fail(status);
        }
        // Stop all three preparation dispatches on a prior error.
        if(status!=0) InterlockedOr(scratch[0].y,status);
    }
    else if(status==0) advanceLink(id);
}
