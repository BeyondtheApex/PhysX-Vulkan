// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_JOINTS
#include "ArticulationMath.slangh"

// Each tree is owned by one invocation for the duration of a sweep.
// Children are visited newest first. No subgroup or floating atomic
// operations are needed to order impulses reaching a shared parent.
static const uint invalid=0xffffffff;
uint controlBase(uint j) { return 6*p.links+5*j; }

bool validPose(uint at)
{
    float4 q=asfloat(controls[at+1]);
    float norm=mad(q.w,q.w,inner(q.xyz,q.xyz));
    return all(isfinite(asfloat(controls[at].xyz))) && isfinite(norm) && abs(norm-1)<=1e-2;
}
void initialize(uint4 t)
{
    for(uint i=t.x;i<t.x+t.y;++i)
    {
        uint at=solverBase(i),stack=traversalBase(i);
        for(uint k=0;k<5;++k) scratch[at+k]=0;
        for(uint k=0;k<4;++k) scratch[feedbackBase(i)+k]=0;
        Pair d=displacement(i);
        if(!all(isfinite(d.top)) || !all(isfinite(d.bottom))) fail(256);
        if(p.setup==3)
        {
            if(i!=t.x && (!validPose(6*i) || !validPose(6*i+2))) fail(256);
            uint pose=stepBase(i);
            put(pose,float4(links[i].position.xyz,0));
            put(pose+1,links[i].rotation);
            put(pose+2,float4(0,0,0,1));
            storePair(pose+3,d);
            storePair(pose+5,(Pair)0);
        }
        // The root has no sibling. Across frames its unused slot tracks
        // which sleep bank the next publication must read.
        uint sibling=i==t.x && (p.flags&1)!=0?scratch[stack].y:invalid;
        if(i!=t.x)
        {
            uint parent=traversalBase(links[i].parent);
            sibling=scratch[parent].x;
            scratch[parent].x=i;
        }
        scratch[stack]=uint4(invalid,sibling,0,0);
    }
    for(uint j=t.z;j<t.z+t.w;++j)
    {
        uint c=controlBase(j);
        float4 f=asfloat(controls[c+4]);
        float2 curve=asfloat(controls[c+3].zw);
        float speed=motion[j].linear.w;
        if(!all(isfinite(f)) || any(f<0) || !all(isfinite(curve)) || any(curve<0) ||
           !isfinite(speed) || speed<0) fail(256);
        scratch[impulseBase(j)]=scratch[rowBase(j)+11];
        if(p.setup==3) scratch[jointBase(j)].w=controls[c+1].x;
    }
}

// Intersection of the speed-effort and resistance envelopes. Each half
// of the curve has its own sign and possibly a zero slope.
float2 bounds(float dev,float cap,float response,float slope,float proposed)
{
    const float eps=1.1920928955078125e-7;
    const float inf=asfloat(0x7f7fffffu);
    bool positive=proposed>0;
    float d1=positive?response-slope:response+slope;
    float d2=positive?response+slope:response-slope;
    float lo=dev-cap,hi=dev+cap;
    if(positive)
    {
        if(abs(d2)<eps) return float2(-inf,inf);
        if(abs(d1)<eps) return float2(abs(lo)>=eps && lo>0?inf:0,hi/d2);
        float x=lo/d1,y=hi/d2;
        if(d1>=0) return float2(max(0,x),min(y,proposed));
        return float2(0,min(min(x,y),proposed));
    }
    if(abs(d1)<eps) return float2(-inf,inf);
    if(abs(d2)<eps) return float2(lo/d1,abs(hi)<eps || hi>0?0:-inf);
    float x=lo/d1,y=hi/d2;
    if(d2>=0) return float2(max(x,proposed),min(0,y));
    return float2(max(max(x,y),proposed),0);
}

float clampDrive(float v,float previous,float proposed,float response,float speed,float effort,float gradient,float resistance)
{
    float dev=mad(previous,response,-v);
    float2 a=bounds(dev,speed,response,gradient,proposed);
    float2 b=float2(-effort,effort);
    if(resistance!=0) b=bounds(dev,effort/resistance,response,1.0/resistance,proposed);
    float lo=max(a.x,b.x),hi=min(a.y,b.y);
    return lo>hi?0:clamp(proposed,lo,hi);
}

float positionLimit(float2 errors,float dp,float2 response,inout float4 applied,inout float v)
{
    float future=mad(v,p.stepDt,dp);
    float2 curr=errors+float2(dp,-dp);
    float2 next=errors+float2(future,-future);
    bool low=curr.x<0 || next.x<0;
    bool high=!low && (curr.y<0 || next.y<0);
    float gap=low?curr.x:curr.y;
    float df;
    if((low || high) && (gap>=0 || (p.flags&4)==0))
    {
        precise float target=(low?-gap:gap)*p.invDt;
        if(gap<0) target*=p.bias;
        precise float deltaV=target-v;
        df=low?max(0,mad(deltaV,response.y,applied.z))-applied.z:
               min(0,mad(deltaV,response.y,applied.w))-applied.w;
    }
    else
    {
        low=v>0;
        float stop=-v*response.y;
        df=low?max(stop,-applied.z):min(stop,-applied.w);
    }
    if(low) applied.z+=df;
    else applied.w+=df;
    v=mad(df,response.x,v);
    return df;
}

float solveRow(uint j,float dp,float4 r,inout float v)
{
    uint at=controlBase(j),row=rowBase(j);
    bool velocity=(p.flags&4)!=0;
    bool subset=p.tgs!=0 && p.substeps!=0 && !velocity;
    float dt=subset?p.stepDt:p.gravityDt.w;
    float4 applied=asfloat(scratch[impulseBase(j)]);
    float4 f=asfloat(controls[at+4]);
    float3 friction=f.xyz*dt;
    bool legacy=friction.x==0 && friction.z==0;
    float df=0;
    if(legacy)
    {
        float prior=p.tgs!=0?0:applied.y;
        applied.y=clamp(mad(-v,r.y,prior),-r.z,r.z);
        df=applied.y-prior;
        v=mad(df,r.x,v);
    }
    float effort=asfloat(controls[at+2].w)*dt;
    float prior=effort>0 && subset?0:applied.x;
    float proposed=prior;
    float3 error=read3(row+9);
    if(!(velocity && p.tgs!=0))
    {
        float4 drive=asfloat(scratch[row+10]);
        precise float speed=v*drive.z;
        proposed=mad(prior,drive.w,speed)+drive.x;
        proposed=mad(p.elapsed,error.z,mad(-dp,drive.y,proposed));
    }
    float driveDelta;
    if(effort>0)
    {
        float external=read3(projectionBase(j)+5).z*dt;
        float2 curve=asfloat(controls[at+3].zw);
        float bounded=clampDrive(v,prior+external,proposed+external,r.x,f.w,effort,curve.x/dt,curve.y*dt)-external;
        driveDelta=bounded-prior;
        applied.x+=driveDelta;
    }
    else
    {
        applied.x=clamp(proposed,-r.w,r.w);
        driveDelta=applied.x-prior;
    }
    v=mad(driveDelta,r.x,v);
    if(!legacy)
    {
        float old=subset?0:applied.y;
        float total=mad(-v,r.y,old);
        if(abs(total)>friction.x)
        {
            float cap=mad(friction.z,abs(v),friction.y);
            total=clamp(total,-cap,cap);
        }
        df=total-old;
        applied.y+=df;
        v=mad(df,r.x,v);
    }
    float limit=0;
    if(controls[at].y==1) limit=positionLimit(error.xy,dp,r.xy,applied,v);
    put(impulseBase(j),applied);
    return df+driveDelta+limit;
}

#ifdef ARTICULATION_STATIC_CONTACTS
#include "ArticulationContactRows.slangh"

// Prescribed velocities have already been projected into the targets.
// Preserve the velocity delta from the whole run, including FP rounding
// between successive friction and normal rows on the same link.
void solveStaticLink(uint i,inout Pair v,inout Pair impulse,inout Pair dv)
{
    uint2 span=scratch[staticRange(i)].xy;
    if(span.x==span.y) return;
    Pair previous=v,d=displacement(i),zero=(Pair)0;
    for(uint j=span.x;j<span.y;++j)
    {
        bool first=scratch[contactBase(j)].x>=p.bodies;
        ContactState s=solveContact(j,first?v:zero,first?zero:v,first?d:zero,first?zero:d,
                                    float2(1),(p.flags&4)!=0,(p.flags&8)==0,false);
        v=first?s.v0:s.v1;
        impulse=addPair(impulse,first?s.imp0:s.imp1);
    }
    dv=addPair(dv,addPair(v,neg(previous)));
}
#endif

void solve(uint a,uint4 t)
{
    uint root=t.x;
    Pair z=readPair(solverBase(root));
    Pair dv=(Pair)0,imp=(Pair)0;
    uint order=p.flags&3;
    if(links[root].flags.z==0 && order!=1)
        dv=multiplySpatial(readMatrix(inverseBase(a)),neg(z));
    uint stack=traversalBase(root);
    storePair(stack+1,dv);
#ifdef ARTICULATION_STATIC_CONTACTS
    if(links[root].flags.z==0 && order!=1)
    {
        Pair rootV=addPair(readPair(accelBase(root)+4),dv);
        solveStaticLink(root,rootV,imp,dv);
    }
#endif
    storePair(stack+3,imp);
    uint i=scratch[stack].x;
    bool returning=false;
    while(i!=invalid && i!=root)
    {
        Link l=links[i];
        uint parent=l.parent;
        uint frame=traversalBase(i),up=traversalBase(parent),state=solverBase(i);
        if(returning)
        {
            Pair prior=readPair(state);
            storePair(state,addPair(addPair(prior,imp),neg(readPair(state+2))));
            float3 q;
            Pair transmitted=parentImpulse(i,l,imp,q);
            put(state+4,float4(read3(state+4)+q,0));
            imp=addPair(readPair(up+3),transmitted);
            // The saved parent velocity is from entry into the subtree.
            // Reapply the entire accumulated impulse for the next sibling.
            dv=addPair(readPair(up+1),combinedVelocity(parent,neg(imp)));
            storePair(up+3,imp);
            uint sibling=scratch[frame].y;
            returning=sibling==invalid;
            i=returning?parent:sibling;
        }
        else
        {
            Pair va=addPair(dv,readPair(accelBase(parent)+4));
            dv.bottom+=orderedCross(dv.top,offsetOfLink(i,l));
            float3 rhs=projectedRhs(l,dv,read3(state+4));
            dv=addPair(dv,jointVelocity(l,rhs,(Pair)0));
            storePair(frame+1,dv);
            Pair vb=addPair(dv,readPair(accelBase(i)+4));
            Pair child=(Pair)0;
            for(uint k=0;k<l.dofs;++k)
            {
                uint j=l.dof+k,row=rowBase(j);
                Pair r0=readPair(row),r1=readPair(row+2);
                float4 r=asfloat(scratch[row+8]);
                float v=project(r1,vb)-project(r0,va);
                float delta=0;
                if(order!=2)
                {
                    float dp=project(r1,displacement(i))-project(r0,displacement(parent));
                    delta=solveRow(j,dp,r,v);
                }
                float maxSpeed=motion[j].linear.w;
#ifdef ARTICULATION_STATIC_CONTACTS
                if(order==0 && abs(v)>maxSpeed)
#else
                if(order!=1 && abs(v)>maxSpeed)
#endif
                {
                    precise float correction=(clamp(v,-maxSpeed,maxSpeed)-v)*r.y;
                    delta+=correction;
                }
                va=accumulate(va,readPair(row+4),-delta);
                Pair db=readPair(row+6);
                vb=accumulate(vb,db,-delta);
                dv=accumulate(dv,db,-delta);
                imp=accumulate(imp,r0,delta);
                child=accumulate(child,r1,-delta);
            }
#ifdef ARTICULATION_STATIC_CONTACTS
            Pair internal=child;
            if(order!=1) solveStaticLink(i,vb,child,dv);
            if(order==2)
            {
                // Limits after contacts see the parent's response to
                // this child's static impulse. Do not defer it twice.
                float3 unusedQ;
                // In this limit preview the pinned SDK indexes the tree's
                // DOF base. The return sweep still uses the child's DOFs.
                Link preview=l;
                preview.dof=t.z;
                Pair delta=parentImpulse(i,preview,addPair(child,neg(internal)),unusedQ);
                Pair parentChange=combinedVelocity(parent,neg(delta));
                Pair beforeLimit=child;
                for(uint k=0;k<l.dofs;++k)
                {
                    uint j=l.dof+k,row=rowBase(j);
                    Pair r0=readPair(row),r1=readPair(row+2);
                    float v=project(r1,vb)-project(r0,addPair(va,parentChange));
                    float speed=motion[j].linear.w;
                    precise float limit=abs(v)>speed?(clamp(v,-speed,speed)-v)*asfloat(scratch[row+8].y):0;
                    va=accumulate(va,readPair(row+4),-limit);
                    Pair db=readPair(row+6);
                    vb=accumulate(vb,db,-limit);
                    dv=accumulate(dv,db,-limit);
                    imp=accumulate(imp,r0,limit);
                    child=accumulate(child,r1,-limit);
                }
                internal=addPair(internal,addPair(child,neg(beforeLimit)));
            }
            storePair(state+2,internal);
#else
            storePair(state+2,child);
#endif
            storePair(up+3,imp);
            imp=child;
            uint first=scratch[frame].x;
            returning=first==invalid;
            if(!returning) i=first;
        }
    }
    storePair(solverBase(root),addPair(z,imp));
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
    if(p.phase==10)
    {
        // Validate every range before a separate dispatch writes any
        // per-mimic results. Corrupt ranges cannot alias another tree.
        if(p.mimics!=0)
        {
            uint base=6*p.links+5*p.dofs+a;
            uint2 range=controls[base].xy;
            uint end=a+1==p.trees?p.mimics:controls[base+1].x;
            if((a==0 && range.x!=0) || range.x>end || end>p.mimics || range.y!=end-range.x)
            { fail(2048); return; }
        }
        if(p.tendons!=0)
        {
            uint at=tendonTable()+a;
            uint4 range=controls[at];
            uint2 end=a+1==p.trees?uint2(p.tendons,p.attachments):controls[at+1].xz;
            if((a==0 && any(range.xz!=0)) || any(range.xz>end) ||
               any(end>uint2(p.tendons,p.attachments)) || any(range.yw!=end-range.xz))
            { fail(4096); return; }
        }
        initialize(t);
    }
    else if(partitionPending(t.x) || scratch[traversalBase(t.x)].w>=2) fail(512);
    else solve(a,t);
}
