// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_JOINTS
#define ARTICULATION_PUBLISH
#include "ArticulationMath.slangh"

void save(uint dst,float4 v)
{
    if(!all(isfinite(v))) fail(8);
    banks[dst]=asuint(v);
}
void updateSleep(uint i,float4 q,float threshold,inout float4 linear,inout float4 angular)
{
    if((p.flags&2)!=0) return;
    float dt=p.gravityDt.w,wake=linear.w;
    const float reset=20.0*0.02;
    float3 lin=0,ang=0;
    bool refresh=false;
    if(wake<reset*0.5 || wake<dt)
    {
        Pair position=readPair(stepBase(i)+5);
        if(p.tgs!=0)
        {
            position.top*=1.0/dt;
            position.bottom*=1.0/dt;
        }
        lin=linear.xyz+position.bottom;
        ang=angular.xyz+rotateInv(q,position.top);
        float4 inv=links[i].inverseInertiaMass;
        float3 inertia=1.0/select(inv.xyz>0,inv.xyz,float3(1));
        precise float3 squared=ang*ang;
        precise float energy=0.5*(inner(squared,inertia)*(inv.w==0?1:inv.w)+inner(lin,lin));
        if(!isfinite(energy)) fail(8);
        if(energy>=threshold)
        {
            wake=(threshold==0?2.0:min(energy/threshold,2.0))*(0.5*reset);
            lin=ang=0;
            refresh=true;
        }
    }
    if(!refresh) wake=max(0.0,wake-dt);
    if(wake==0) lin=ang=0;
    linear=float4(lin,wake);
    angular=float4(ang,0);
}

// The solver stores impulses at the COM. The public wrench is expressed
// at the child joint origin in the child joint's coordinate system.
Pair incoming(uint i,float4 q,Pair acceleration,float invDt)
{
    uint at=subtreeBase(i);
    Pair ext=readPair(at+9);
    if(p.substeps!=0) ext=addPair(ext,readPair(base(i)+11));
    Pair z=accumulate(addPair(ext,readPair(at+11)),readPair(solverBase(i)),invDt);
    Pair force=addPair(multiplySpatial(readMatrix(at),acceleration),z);
    float3 offset=rotate(q,asfloat(controls[6*i+2].xyz));
    // F cross d is the moment change for a shift from COM to joint.
    force.bottom+=orderedCross(force.top,offset);
    float4 joint=frameProduct(q,asfloat(controls[6*i+3]));
    return pairOf(rotateInv(joint,force.top),rotateInv(joint,force.bottom));
}
void linkResult(uint i,uint src,uint dst)
{
    Link l=links[i];
    uint root=scratch[treeBase(l.tree)].x;
    uint4 state=scratch[traversalBase(root)];
    if(state.w!=3 || (state.y!=0xffffffffu && state.y!=(p.flags&1))) { fail(512); return; }
    uint index=p.trees+10*i;
    float threshold=asfloat(banks[src+l.tree].x);
    float4 linear=asfloat(banks[src+index+8]),angular=asfloat(banks[src+index+9]);
    if(!isfinite(threshold) || threshold<0 || !all(isfinite(linear)) || linear.w<0 ||
       !all(isfinite(angular))) { fail(1024); return; }
    uint pose=stepBase(i),acc=accelBase(i);
    float4 q=asfloat(scratch[pose+1]);
    float invDt=1.0/p.gravityDt.w;
    Pair a=readPair(acc);
    if(i!=root) a=addPair(a,readPair(acc+2));
    a=accumulate(a,readPair(feedbackBase(i)),invDt);
    Pair force=(Pair)0;
    if(i!=root) force=incoming(i,q,a,invDt);
    updateSleep(i,q,threshold,linear,angular);
    uint outAt=dst+index;
    save(outAt,asfloat(scratch[pose]));
    save(outAt+1,q);
    save(outAt+2,float4(read3(acc+4),asfloat(banks[src+index+2].w)));
    save(outAt+3,float4(read3(acc+5),asfloat(banks[src+index+3].w)));
    save(outAt+4,float4(a.top,0));
    save(outAt+5,float4(a.bottom,0));
    save(outAt+6,float4(force.top,0));
    save(outAt+7,float4(force.bottom,0));
    save(outAt+8,linear);
    save(outAt+9,angular);
}
void treeResult(uint a,uint src,uint dst)
{
    uint4 t=scratch[treeBase(a)];
    uint4 state=banks[src+a];
    float prior=asfloat(state.y);
    if(!isfinite(prior) || prior<0) { fail(1024); return; }
    float wake=0;
    for(uint i=t.x;i<t.x+t.y;++i) wake=max(wake,asfloat(banks[dst+p.trees+10*i+8].w));
    // Clear only eACTIVATE_THIS_FRAME and eDEACTIVATE_THIS_FRAME.
    state.z&=~24u;
    if(prior==0 && wake!=0) state.z|=8;
    if(prior!=0 && wake==0) state.z|=16;
    state.y=asuint(wake);
    banks[dst+a]=state;
    scratch[traversalBase(t.x)].y=1-(p.flags&1);
    scratch[traversalBase(t.x)].w=4;
}
[numthreads(64,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint active=p.flags>>8;
    if(lane>=active) return;
    uint id=group.x*active+lane+group.y*p.rowSize;
    if(id>=(p.phase==19?p.links:p.trees)) return;
    uint status;
    InterlockedOr(scratch[0].x,0,status);
    if(status!=0) return;
    uint size=p.trees+10*p.links;
    uint src=(p.flags&1)!=0?size:0;
    if(p.phase==19) linkResult(id,src,size-src);
    else treeResult(id,src,size-src);
}
