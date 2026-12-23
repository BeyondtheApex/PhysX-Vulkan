// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_JOINTS
#include "ArticulationMath.slangh"
#include "ArticulationPath.slangh"
#include "ArticulationCoupling.slangh"

uint attachment(uint j) { return tendonTable()+p.trees+2*p.tendons+3*j; }
uint work(uint j) { return traversalBase(p.links)+p.pathCapacity+p.mimics+8*j; }

// Phase 10 checked the ranges across trees. Validate the local partition
// and all edges before any response walk. The attachment mask is a pair
// of words, independent of subgroup width and shaderInt64 support.
uint highestNode(uint2 mask)
{
    return mask.y!=0?32+firstbithigh(mask.y):firstbithigh(mask.x);
}
bool validTendon(uint4 t,uint first,uint n,bool fixedJoint)
{
    uint2 pending=uint2(1,0),seen=0;
    for(uint k=0;k<n;++k)
    {
        if(!any(pending)) return false;
        uint id=highestNode(pending);
        if(id>=n) return false;
        uint2 bit=0;
        bit[id>>5]=1u<<(id&31);
        pending^=bit;
        seen|=bit;
        uint at=attachment(first+id);
        uint4 v=controls[at];
        if(v.x<t.x || v.x>=t.x+t.y || any(v.zw&(pending|seen)) ||
           !all(isfinite(asfloat(controls[at+1]))) || !all(isfinite(asfloat(controls[at+2].xyz)))) return false;
        if(id==0)
        {
            if(v.y!=0xffffffff) return false;
        }
        else
        {
            if(v.y>=n) return false;
            uint4 parent=controls[attachment(first+v.y)];
            if(!any(parent.zw&bit)) return false;
            if(fixedJoint)
            {
                // Fixed tendon edges follow actual joints. Node numbering
                // from the SDK is parent first, which the reverse pass uses.
                float axisId=asfloat(controls[at+1].y);
                if(v.y>=id || v.x==t.x || links[v.x].parent!=parent.x ||
                   axisId<0 || axisId>=6 || floor(axisId)!=axisId) return false;
                uint localAxis=localDof(v.x,uint(axisId));
                if(localAxis>=3) return false;
                scratch[work(first+id)].x=links[v.x].dof+localAxis;
            }
        }
        pending|=v.zw;
    }
    return !any(pending);
}

float3 spring(float k,float damping,float response)
{
    precise float a=p.stepDt*mad(p.stepDt,k,damping);
    float x=response>0?1.0/mad(a,response,1.0):0;
    precise float kx=-k*x;
    return float3(kx*p.stepDt,-x*a,p.tgs!=0?1:1-x);
}

void setupSpring(uint root,uint a,uint b,Pair row0,Pair row1,float4 params,uint dst)
{
    uint i=a,j=b;
    while(i!=j)
    {
        if(i>j) i=links[i].parent;
        else j=links[j].parent;
    }
    // Both paths together contain at most tree.count-1 edges. Use
    // one free traversal column, leaving all sibling pointers intact.
    uint stack=traversalBase(root)+2,depth=0;
    Pair za=ascend(stack,5,a,i,depth,neg(row0));
    uint mid=depth;
    Pair zb=ascend(stack,5,b,i,depth,row1);
    Pair dv=combinedVelocity(i,neg(addPair(za,zb)));
    float r0=project(row0,descend(stack,5,mid,0,dv));
    float r1=project(row1,descend(stack,5,depth,mid,dv));
    float response=r0-r1;
    if(!isfinite(response)) { fail(8); return; }
    storePair(dst+1,row0);
    storePair(dst+3,row1);
    float3 rest=spring(params.x,params.y,response);
    float3 limit=spring(params.z,params.y,response);
    put(dst+5,float4(rest,r0));
    put(dst+6,float4(limit.xz,0,0));
    scratch[dst+7]=0;
}

float3 worldPoint(uint at,out float3 arm)
{
    uint pose=stepBase(controls[at].x);
    arm=rotate(asfloat(scratch[pose+1]),asfloat(controls[at+1].xyz));
    return read3(pose)+arm;
}

// The highest pending bit is visited first. A branch contributes one
// distance constraint per leaf, in the GPU SDK's attachment order.
// TGS refreshes lengths each iteration but keeps the original Jacobian.
void measure(uint root,uint first,float4 params,bool setup)
{
    uint start=attachment(first);
    float3 ra;
    worldPoint(start,ra);
    uint2 pending=controls[start].zw;
    uint count=0;
    scratch[work(first)].x=asuint(params.w*asfloat(controls[start+1].w));
    Pair row0=(Pair)0;
    while(any(pending))
    {
        uint id=highestNode(pending);
        pending[id>>5]^=1u<<(id&31);
        uint at=attachment(first+id);
        uint4 v=controls[at];
        float3 rb,unused;
        precise float3 dif=worldPoint(attachment(first+v.y),unused)-worldPoint(at,rb);
        precise float d=sqrt(inner(dif,dif));
        float u=mad(d,asfloat(controls[at+1].w),asfloat(scratch[work(first+v.y)].x));
        if(!isfinite(u)) { fail(8); return; }
        scratch[work(first+id)].x=asuint(u);
        // Keep the rounded distance. Folding 1/sqrt(x) to rsqrt(x)
        // can flip the sign of r0-r1 at a rigidly locked endpoint.
        precise float3 normal=d>.001f?dif*(1.0/max(d,1.17549435e-38)):float3(0);
        if(setup && v.y==0) row0=pairOf(normal,orderedCross(ra,normal));
        if(any(v.zw)) pending|=v.zw;
        else if(setup)
        {
            scratch[work(first+count++)].y=first+id;
            Pair row1=pairOf(normal,orderedCross(rb,normal));
            setupSpring(root,controls[start].x,v.x,row0,row1,params,work(first+id));
        }
    }
    if(setup) scratch[work(first)].z=count;
}

Pair childDelta(uint i,Pair dv)
{
    Link l=links[i];
    dv.bottom+=orderedCross(dv.top,offsetOfLink(i,l));
    float3 rhs=projectedRhs(l,dv,read3(solverBase(i)+4));
    return addPair(dv,jointVelocity(l,rhs,(Pair)0));
}

Pair liveVelocity(uint tree,uint root,uint end)
{
    Pair dv=(Pair)0;
    if(links[root].flags.z==0)
        dv=multiplySpatial(readMatrix(inverseBase(tree)),neg(readPair(solverBase(root))));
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
        dv=childDelta(i,dv);
    }
    return addPair(dv,readPair(accelBase(end)+4));
}

void solveLeaves(uint tree,uint root,uint first)
{
    uint4 start=scratch[work(first)];
    if(start.z==0) return;
    uint a=controls[attachment(first)].x;
    float parentV=project(readPair(work(start.y)+1),liveVelocity(tree,root,a));
    for(uint j=start.z;j>0;--j)
    {
        uint id=scratch[work(first+j-1)].y;
        uint at=attachment(id),dst=work(id),b=controls[at].x;
        float3 lengths=asfloat(controls[at+2].xyz);
        float u=asfloat(scratch[dst].x);
        float error=lengths.x-u;
        float limit=u>lengths.z?lengths.z-u:u<lengths.y?lengths.y-u:0;
        Pair row0=readPair(dst+1),row1=readPair(dst+3);
        float speed=project(row1,liveVelocity(tree,root,b))-parentV;
        float4 rest=asfloat(scratch[dst+5]);
        float2 stop=asfloat(scratch[dst+6].xy);
        float2 old=asfloat(scratch[dst+7].xy);
        float force=mad(old.x,rest.z,mad(error,rest.x,speed*rest.y));
        precise float prior=old.y*stop.y;
        float reaction=mad(limit,stop.x,prior);
        float delta=(force-old.x)+(reaction-old.y);
        if(!isfinite(delta)) { fail(8); return; }
        put(dst+7,float4(force,reaction,0,0));
        parentV=mad(-delta,rest.w,parentV);
        if(delta!=0)
        {
            precise float3 za=row0.top*delta,ta=row0.bottom*delta;
            precise float3 zb=-row1.top*delta,tb=-row1.bottom*delta;
            applyJointPair(root,a,0,b,0,pairOf(za,ta),pairOf(zb,tb));
        }
    }
}

#include "ArticulationFixedTendon.slangh"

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
    if(partitionPending(t.x) || scratch[traversalBase(t.x)].w>=2) { fail(512); return; }
    uint4 range=controls[tendonTable()+tree];
    uint cursor=range.z,end=cursor+range.w;
    uint previousKind=0;
    for(uint j=range.x;j<range.x+range.y;++j)
    {
        uint at=tendonTable()+p.trees+2*j;
        uint2 slice=controls[at].xy;
        uint kind=controls[at].z;
        float4 params=asfloat(controls[at+1]);
        if(p.phase==26)
        {
            if(slice.x!=cursor || slice.y==0 || slice.y>64 || slice.y>end-cursor || !all(isfinite(params)))
            { fail(4096); return; }
            if(kind>1 || kind<previousKind) { fail(4096); return; }
            previousKind=kind;
            if(!validTendon(t,cursor,slice.y,kind!=0)) { fail(4096); return; }
            if(kind==0) measure(t.x,cursor,params,true);
            else setupFixed(t.x,cursor,params);
        }
        else if(kind!=0) solveFixed(tree,t.x,cursor,slice.y,params.w);
        else
        {
            if(p.tgs!=0) measure(t.x,cursor,params,false);
            solveLeaves(tree,t.x,cursor);
        }
        cursor+=slice.y;
    }
    if(cursor!=end) fail(4096);
}
