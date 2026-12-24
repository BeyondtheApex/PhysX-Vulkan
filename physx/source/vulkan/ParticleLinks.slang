// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_IMPULSES
#define ARTICULATION_PARTICLES
#include "ArticulationMath.slangh"

// impulses aliases the shared particle body table in this pass.
// firstPatch is the sparse node capacity and patchCount is the first
// slot after the regular rigid solver. One contiguous range per tree.
void setupParticleLink(uint i)
{
    Link l=links[i];
    uint4 tree=scratch[treeBase(l.tree)];
    uint node=asuint(l.position.w);
    if(node>=p.firstPatch) { fail(8192); return; }
    if(i==tree.x) impulses[node]=uint4(p.patchCount+i,tree.y,i,0);
    uint at=p.firstPatch+8*(p.patchCount+i);
    impulses[at]=asuint(float4(l.position.xyz,1));
    uint matrixAt=p.firstPatch+8*(p.patchCount+p.links)+9*i;
    [unroll] for(uint k=0;k<9;++k) impulses[matrixAt+k]=scratch[responseBase(i)+k];
}

void snapshot(uint i)
{
    uint at=p.firstPatch+8*(p.patchCount+i)+4;
    [unroll] for(uint k=0;k<4;++k)
        impulses[at+k]=(k<2 || p.tgs!=0)?scratch[outputBase(i)+k*p.links]:uint4(0);
}

// Each link's contribution is the negative of the raw contact impulse,
// divided once after all systems have contributed to the same slot.
// Reuse the existing tree traversal temporaries and accumulate directly
// into the deferred velocity and incoming joint force state.
void applyParticleImpulses(uint tree)
{
    uint4 t=scratch[treeBase(tree)];
    uint root=t.x,stack=traversalBase(root);
    if(partitionPending(root) || scratch[stack].w>=2) { fail(512); return; }
    bool changed=false;
    for(uint i=root;i<root+t.y;++i)
    {
        uint src=8*(p.patchCount+i);
        float4 lin=asfloat(uint4(sums[src],sums[src+1],sums[src+2],sums[src+3]));
        float3 ang=asfloat(uint3(sums[src+4],sums[src+5],sums[src+6]));
        if(!all(isfinite(lin)) || !all(isfinite(ang)) || lin.w<0) { fail(8192); return; }
        if(lin.w!=0) changed=true;
        float scale=-1.f/max(1.f,lin.w);
        spatial(traversalBase(i)+3,lin.xyz*scale,ang*scale);
    }
    if(!changed) return;
    for(uint index=t.y;index>0;--index)
    {
        uint i=root+index-1;
        uint state=solverBase(i);
        Pair z=readPair(traversalBase(i)+3);
        Pair sum=addPair(readPair(state),z);
        spatial(state,sum.top,sum.bottom);
        if(i==root) break;
        Link l=links[i];
        float3 q;
        uint up=traversalBase(l.parent)+3;
        Pair parent=addPair(readPair(up),parentImpulse(i,l,z,q));
        spatial(up,parent.top,parent.bottom);
        put(state+4,float4(read3(state+4)+q,0));
    }
    scratch[stack].z=1;
}

[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.rowSize;
    // The final descriptor aliases binding 2 to the one-word scene
    // status. Do this after articulation finalization, before user writes.
    if(p.phase==3)
    {
        if(i==0 && scratch[0].x!=0) InterlockedOr(sums[0],0x04000000u);
        return;
    }
    if(i>=(p.phase==2?p.trees:p.links)) return;
    uint status;
    InterlockedOr(scratch[0].x,0,status);
    if(status!=0) return;
    if(p.phase==0) setupParticleLink(i);
    else if(p.phase==1) snapshot(i);
    else applyParticleImpulses(i);
}
