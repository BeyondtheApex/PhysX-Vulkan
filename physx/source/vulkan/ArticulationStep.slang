// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_JOINTS
#include "ArticulationMath.slangh"

float4 conjugateQ(float4 q) { return float4(-q.xyz,q.w); }
float4 shortest(float4 q) { return q.w<0?-q:q; }
float4 normalizedQ(float4 q)
{
    float m=mad(q.w,q.w,inner(q.xyz,q.xyz));
    if(m<=0 || !isfinite(m)) { fail(8); return 0; }
    return q*rsqrt(m);
}
// Round the first x product in the scalar component. For pose
// propagation the vector part also starts with the other w product.
float4 compose(float4 a,float4 b)
{
    precise float x=a.x*b.x;
    return float4(product(a,b).xyz,mad(-a.z,b.z,mad(-a.y,b.y,mad(a.w,b.w,-x))));
}
float4 composePose(float4 a,float4 b)
{
    precise float3 v=mad(b.www,a.xyz,a.www*b.xyz);
    v=mad(a.yzx,b.zxy,v);
    v=mad(-b.yzx,a.zxy,v);
    return float4(v,compose(a,b).w);
}
float4 turn(float3 unit,float angle)
{
    precise float4 r=float4(unit*sin(.5*angle),cos(.5*angle));
    return r;
}
float3 rotationVector(float4 q)
{
    float s2=inner(q.xyz,q.xyz);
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
void childPose(uint i,Link l,Pair v,inout float3 pos,inout float4 rot)
{
    uint parent=stepBase(l.parent);
    float4 pq=asfloat(scratch[parent+1]);
    float4 frameA=asfloat(controls[6*i+1]),frameB=asfloat(controls[6*i+3]);
    float4 relative=normalizedQ(product(frameB,conjugateQ(frameA)));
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
            world=compose(turn(direction,angle),world);
        }
        local=shortest(normalizedQ(compose(conjugateQ(world),pq)));
        float3 r=rotationVector(shortest(compose(local,conjugateQ(relative))));
        for(uint j=l.dof;j<l.dof+l.dofs;++j)
        {
            float4 joint=asfloat(scratch[jointBase(j)]);
            joint.w=-inner(motion[j].angularSpeed.xyz,r);
            put(jointBase(j),joint);
        }
    }
    else if(l.flags.y!=0)
    {
        uint j=l.dof;
        float4 joint=asfloat(scratch[jointBase(j)]);
        float q=mad(joint.y,p.stepDt,joint.w);
        if(l.flags.y==1) offset=motion[j].linear.xyz*q;
        else
        {
            if(l.flags.y==2)
            {
                const float twoPi=6.283185307179586;
                if(q>twoPi) q-=2*twoPi;
                else if(q< -twoPi) q+=2*twoPi;
                q=clamp(q,-2*twoPi,2*twoPi);
            }
            local=normalizedQ(composePose(shortest(turn(motion[j].angularSpeed.xyz,-q)),relative));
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
        if(l.flags.z!=0) continue;
        Pair v=readPair(accelBase(i)+4);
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
    step(scratch[treeBase(a)]);
}
