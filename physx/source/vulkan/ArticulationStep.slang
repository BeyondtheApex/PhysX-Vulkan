// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_JOINTS
#include "ArticulationMath.slangh"

float4 conjugateQ(float4 q) { return float4(-q.xyz,q.w); }
float4 shortest(float4 q) { return q.w<0?-q:q; }
float4 normalizedQ(float4 q,bool roundX=false)
{
    precise float x2=q.x*q.x;
    float m=mad(q.w,q.w,roundX?mad(q.z,q.z,mad(q.y,q.y,x2)):inner(q.xyz,q.xyz));
    if(m<=0 || !isfinite(m)) { fail(8); return 0; }
    return q*rsqrt(m);
}
// Pose propagation starts the vector part with the opposite w product.
float4 composePose(float4 a,float4 b)
{
    precise float3 v=mad(b.www,a.xyz,a.www*b.xyz);
    v=mad(a.yzx,b.zxy,v);
    v=mad(-b.yzx,a.zxy,v);
    return float4(v,frameProduct(a,b).w);
}
float4 turn(float3 unit,float angle)
{
    precise float4 r=float4(unit*sin(.5*angle),cos(.5*angle));
    return r;
}
float3 rotationVector(float4 q)
{
    // The frame-end projection rounds x squared first. The substep
    // integration path rounds y squared first.
    precise float x2=q.x*q.x;
    float s2=p.phase==17 && p.tgs!=0?mad(q.z,q.z,mad(q.y,q.y,x2)):inner(q.xyz,q.xyz);
    if(s2<1e-16) return 0;
    // Keep the reciprocal square root for both products. Contracting
    // s2*rsqrt(s2) to sqrt(s2) perturbs the angle near identity.
    float inv=max(rsqrt(s2),1.17549435e-38);
    precise float3 unit=q.xyz*inv;
    precise float s=s2*inv;
    float angle=abs(q.w)<1e-8?3.141592653589793:2*atan2(s,q.w);
    precise float3 result=unit*angle;
    return result;
}
float4 relativeRotation(uint i)
{
    float4 frameA=asfloat(controls[6*i+1]),frameB=asfloat(controls[6*i+3]);
    return normalizedQ(product(frameB,conjugateQ(frameA)));
}
float wrapAngle(float q)
{
    const float twoPi=6.283185307179586;
    if(q>twoPi) q-=2*twoPi;
    else if(q< -twoPi) q+=2*twoPi;
    q=clamp(q,-2*twoPi,2*twoPi);
    return q;
}
float4 spherical(Link l,float4 world,float4 pq,float4 relative)
{
    float4 local=shortest(normalizedQ(frameProduct(conjugateQ(world),pq)));
    float3 r=rotationVector(shortest(frameProduct(local,conjugateQ(relative))));
    for(uint j=l.dof;j<l.dof+l.dofs;++j)
    {
        float4 joint=asfloat(scratch[jointBase(j)]);
        joint.w=-inner(motion[j].angularSpeed.xyz,r);
        put(jointBase(j),joint);
    }
    return local;
}
// Reconstruct from the accumulated orientations, retaining the full
// joint index even on trees whose local DOF offset exceeds 255.
void enforce(uint4 t)
{
    for(uint i=t.x+1;i<t.x+t.y;++i)
    {
        Link l=links[i];
        if(l.flags.y==2)
        {
            uint at=jointBase(l.dof);
            scratch[at].w=asuint(wrapAngle(asfloat(scratch[at].w)));
        }
        else if(l.flags.y==4)
            spherical(l,asfloat(scratch[stepBase(i)+1]),asfloat(scratch[stepBase(l.parent)+1]),relativeRotation(i));
    }
}
void childPose(uint i,Link l,Pair v,inout float3 pos,inout float4 rot)
{
    uint parent=stepBase(l.parent);
    float4 pq=asfloat(scratch[parent+1]);
    float4 relative=relativeRotation(i);
    float4 local=relative;
    float3 offset=0;
    if(l.flags.y==4)
    {
        precise float speed=sqrt(inner(v.top,v.top));
        precise float angle=speed*p.stepDt;
        float4 world=rot;
        if(angle>1e-6)
        {
            precise float3 direction=v.top*(1.0/max(speed,1.17549435e-38));
            world=frameProduct(turn(direction,angle),world);
        }
        local=spherical(l,world,pq,relative);
    }
    else if(l.flags.y!=0)
    {
        uint j=l.dof;
        float4 joint=asfloat(scratch[jointBase(j)]);
        float q=p.tgs!=0?mad(joint.y,p.stepDt,joint.w):
                         mad(joint.w,p.stepDt,asfloat(controls[6*p.links+5*j+1].x));
        if(l.flags.y==1) offset=motion[j].linear.xyz*q;
        else
        {
            if(l.flags.y==2) q=wrapAngle(q);
            // updateBodiesLaunch1T rounds the relative scalar product
            // and x squared first for revolute joints. The TGS substep
            // rounds the joint scalar product and y squared first.
            float4 dq=shortest(turn(motion[j].angularSpeed.xyz,-q));
            local=p.tgs!=0?normalizedQ(composePose(dq,relative)):normalizedQ(frameProduct(dq,relative),true);
        }
        joint.w=q;
        put(jointBase(j),joint);
    }
    float3 arm=rotate(local,asfloat(controls[6*i].xyz))-asfloat(controls[6*i+2].xyz)+offset;
    rot=normalizedQ(composePose(pq,conjugateQ(local)));
    pos=read3(parent)+rotate(rot,arm);
}

void step(uint4 t)
{
    for(uint i=t.x;i<t.x+t.y;++i)
    {
        uint at=stepBase(i);
        Link l=links[i];
        Pair v;
        if(p.tgs==0)
        {
            uint saved=outputBase(i)+2*p.links;
            v=pairOf(read3(saved+p.links),read3(saved));
            storePair(at+5,v);
        }
        else v=readPair(accelBase(i)+4);
        if(l.flags.z!=0) continue;
        float3 pos=read3(at);
        float4 rot=asfloat(scratch[at+1]);
        if(i==t.x)
        {
            pos=mad(v.bottom,p.stepDt.xxx,pos);
            float3 angular=v.top*p.stepDt;
            float m=inner(angular,angular);
            float4 dq=float4(0,0,0,1);
            if(m>=1e-24)
            {
                precise float3 direction=angular*rsqrt(m);
                dq=turn(direction,sqrt(m));
            }
            rot=normalizedQ(composePose(dq,rot));
        }
        else childPose(i,l,v,pos,rot);
        put(at,float4(pos,0));
        put(at+1,rot);
        if(p.tgs==0) continue;
        put(at+2,shortest(composePose(rot,conjugateQ(l.rotation))));
        Pair dm=readPair(at+3),pm=readPair(at+5);
        Pair delta=accumulate(dm,v,p.stepDt),position=accumulate(pm,v,p.stepDt);
        if(i==t.x)
        {
            // The root's angular increment is also used by the exponential
            // map, so preserve its product rounding before addition.
            precise float3 angular=v.top*p.stepDt;
            delta.top=dm.top+angular;
            position.top=pm.top+angular;
        }
        storePair(at+3,delta);
        storePair(at+5,position);
    }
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
    uint root=traversalBase(t.x);
    uint state=scratch[root].w;
    // 0 initial, 1 position solution exists, 2 poses frozen, 3 complete.
    if(partitionPending(t.x) || state>=2 || (p.phase==17 && state!=1)) { fail(512); return; }
    if(p.phase==17 && p.tgs!=0) enforce(t);
    else step(t);
    scratch[root].w=p.phase==17?2:1;
}
