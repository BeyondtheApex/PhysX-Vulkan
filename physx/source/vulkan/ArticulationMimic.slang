// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_JOINTS
#include "ArticulationMath.slangh"

// Each tree owns its deferred impulses. Visit coupled rows in SDK order
// so a later row sees every earlier impulse, including on shared paths.
uint localDof(uint i,uint axisId)
{
    Link l=links[i];
    for(uint k=0;k<l.dofs;++k)
        if(controls[6*p.links+5*(l.dof+k)].x==axisId) return k;
    return 3;
}

float3 unitDof(uint k,float value)
{
    float3 q=0;
    q[k]=value;
    return q;
}

// Propagate a joint impulse Q together with the spatial impulse Z.
// The live solve also accounts for the spatial impulse at each child COM.
Pair upward(uint i,Pair z,float3 effort,bool live)
{
    Link l=links[i];
    uint at=solverBase(i);
    if(live) storePair(at,addPair(readPair(at),z));
    float3 q=0;
    // Setup sums the projected columns before adding Z. The live
    // impulse path accumulates each column directly into Z.
    Pair result=live?z:(Pair)0;
    [unroll] for(uint k=0;k<3;++k)
    {
        if(k<l.dofs)
        {
            uint j=l.dof+k;
            q[k]=effort[k]-project(axis(j),z);
            result=accumulate(result,readPair(projectionBase(j)+2),q[k]);
        }
    }
    put(at+4,float4(live?read3(at+4)+q:q,0));
    if(!live) result=addPair(result,z);
    result.bottom+=orderedCross(offsetOfLink(i,l),result.top);
    return result;
}

// The parent response already includes the effect of the rest of the
// tree. No root walk is necessary for a diagonal response term.
float diagonal(uint i,uint k)
{
    Link l=links[i];
    float3 q=unitDof(k,1);
    Pair z=upward(i,(Pair)0,q,false);
    scratch[solverBase(i)+4]=0;
    Pair v=combinedVelocity(l.parent,neg(z));
    v.bottom+=orderedCross(v.top,offsetOfLink(i,l));
    return inner(read3(projectionBase(l.dof+k)+4),projectedRhs(l,v,q));
}

// Build a temporary forward chain in the per-link traversal work area.
// Its first row (child/sibling and solver state) stays intact. Storage
// and traffic are proportional to path depth, with no subgroup limit.
float downward(uint root,uint end,uint k,Pair dv,bool live)
{
    uint i=end;
    while(i!=root)
    {
        uint parent=links[i].parent;
        scratch[traversalBase(parent)+1].x=i;
        i=parent;
    }
    while(i!=end)
    {
        i=scratch[traversalBase(i)+1].x;
        Link l=links[i];
        if(live) dv.bottom+=orderedCross(dv.top,offsetOfLink(i,l));
        else dv=translateParent(i,l,dv);
        float3 rhs=projectedRhs(l,dv,read3(solverBase(i)+4));
        if(i==end) return inner(read3(projectionBase(l.dof+k)+4),rhs);
        // The live solver sums joint deltas separately. During setup
        // the reference accumulates them into the parent velocity.
        if(live) dv=addPair(dv,jointVelocity(l,rhs,(Pair)0));
        else dv=jointVelocity(l,rhs,dv);
    }
    return 0;
}

float crossResponse(uint root,uint a,uint ka,uint b,uint kb)
{
    Pair z=(Pair)0;
    for(uint i=a;i!=root;i=links[i].parent)
        z=upward(i,z,i==a?unitDof(ka,1):float3(0),false);
    float r=downward(root,b,kb,combinedVelocity(root,neg(z)),false);
    // Only the source path was touched. Clear its projection before the
    // next unit test or live solve, including when the paths overlap.
    for(uint i=a;i!=root;i=links[i].parent) scratch[solverBase(i)+4]=0;
    return r;
}

void setupRow(uint4 t,uint4 ids,float4 params,uint dst)
{
    uint a=ids.x,b=ids.z;
    if(a<=t.x || b<=t.x || a>=t.x+t.y || b>=t.x+t.y || ids.y>=6 || ids.w>=6 ||
       (a==b && ids.y==ids.w) || !all(isfinite(params)))
    { fail(2048); return; }
    uint ka=localDof(a,ids.y),kb=localDof(b,ids.w);
    if(ka>=3 || kb>=3) { fail(2048); return; }
    float aa=diagonal(a,ka),bb=diagonal(b,kb);
    float ba=crossResponse(t.x,a,ka,b,kb);
    float ab=crossResponse(t.x,b,kb,a,ka);
    precise float square=params.x*params.x;
    float r=mad(square,bb,mad(params.x,ab+ba,aa));
    if(!isfinite(r) || r<=0) { fail(2048); return; }
    scratch[dst]=uint4(ka,kb,asuint(r),0);
}

void applyJointPair(uint root,uint a,float3 qa,uint b,float3 qb)
{
    // Parents precede their children. Advancing the larger index first
    // finds the LCA without per-pair bitfields. If an endpoint is itself
    // the LCA its joint impulse belongs to the common path.
    Pair za=(Pair)0,zb=(Pair)0;
    while(a!=b)
    {
        if(a>b)
        {
            za=upward(a,za,qa,true);
            qa=0;
            a=links[a].parent;
        }
        else
        {
            zb=upward(b,zb,qb,true);
            qb=0;
            b=links[b].parent;
        }
    }
    Pair z=addPair(za,zb);
    float3 common=qa+qb;
    while(a!=root)
    {
        z=upward(a,z,common,true);
        common=0;
        a=links[a].parent;
    }
    storePair(solverBase(root),addPair(readPair(solverBase(root)),z));
    scratch[traversalBase(root)].z=1;
}

void solveRow(uint tree,uint root,uint4 ids,float4 params,uint4 info)
{
    uint a=ids.x,b=ids.z,ka=info.x,kb=info.y;
    Pair dv=(Pair)0;
    if(links[root].flags.z==0)
        dv=multiplySpatial(readMatrix(inverseBase(tree)),neg(readPair(solverBase(root))));
    float4 ja=asfloat(scratch[jointBase(links[a].dof+ka)]);
    float4 jb=asfloat(scratch[jointBase(links[b].dof+kb)]);
    float va=ja.y+downward(root,a,ka,dv,true);
    float vb=jb.y+downward(root,b,kb,dv,true);
    float ratio=params.x,frequency=params.z,damping=params.w,r=asfloat(info.z);
    bool velocity=(p.flags&4)!=0;
    float erp=velocity?0:p.bias,cfm=0;
    if(!velocity && frequency>0 && damping>0)
    {
        precise float mass=1.0/r;
        precise float kp=(frequency*frequency)*mass;
        precise float dampingNumerator=2*frequency*damping;
        // Both ERP and CFM consume the same rounded dt * stiffness.
        precise float scaledK=p.stepDt*kp;
        // The damping term shares the reciprocal mass conversion and
        // is fused with this sum in the SDK GPU solver.
        float d=mad(dampingNumerator,mass,scaledK);
        cfm=1.0/(p.stepDt*d);
        erp=scaledK*(1.0/d);
    }
    float error=mad(ratio,jb.w,ja.w)+params.y;
    float speed=mad(ratio,vb,va);
    precise float scaled=erp*error;
    float impulse=-mad(scaled,p.invDt,speed)*(1.0/(r+cfm));
    if(!isfinite(impulse) || !isfinite(ratio*impulse)) { fail(8); return; }
    applyJointPair(root,a,unitDof(ka,impulse),b,unitDof(kb,ratio*impulse));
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
    uint4 t=scratch[treeBase(tree)];
    if(scratch[traversalBase(t.x)].w>=2) { fail(512); return; }
    uint table=6*p.links+5*p.dofs;
    uint2 range=controls[table+tree].xy;
    for(uint j=range.x;j<range.x+range.y;++j)
    {
        uint at=table+p.trees+2*j;
        uint dst=traversalBase(p.links)+p.pathCapacity+j;
        uint4 ids=controls[at];
        float4 params=asfloat(controls[at+1]);
        if(p.phase==24) setupRow(t,ids,params,dst);
        else solveRow(tree,t.x,ids,params,scratch[dst]);
    }
}
