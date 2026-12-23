// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_JOINTS
#include "ArticulationMath.slangh"

// One invocation owns all rows of one joint. Locked axes have no DOF.
struct Control
{
    uint axisId,motionType,driveType,forces;
    float4 state,gains;
    float2 limits;
};
Control controlAt(uint j)
{
    uint at=6*p.links+5*j;
    uint4 ids=controls[at];
    Control c={ids.x,ids.y,ids.z,ids.w,asfloat(controls[at+1]),asfloat(controls[at+2]),asfloat(controls[at+3].xy)};
    return c;
}

bool valid(Control c,bool linear)
{
    return c.axisId<6 && linear==(c.axisId>=3) && (c.motionType==1 || c.motionType==2) &&
           c.driveType<=2 && c.forces<=1 && all(isfinite(c.state)) && c.state.w>=0 &&
           all(isfinite(c.gains)) && all(c.gains>=0) &&
           (c.motionType!=1 || (all(isfinite(c.limits)) && c.limits.x<c.limits.y));
}

// Frame composition and relative rotation start the scalar part with
// the rounded x product before fusing the two w components.
float4 frameProduct(float4 a,float4 b)
{
    precise float x=a.x*b.x;
    float w=mad(-a.z,b.z,mad(-a.y,b.y,mad(a.w,b.w,-x)));
    return float4(product(a,b).xyz,w);
}
float4 conjugated(float4 q) { return float4(-q.xyz,q.w); }
float3 sphericalError(float4 qa,float4 qb,float3 target)
{
    float4 relative=frameProduct(conjugated(qa),qb);
    precise float angle=sqrt(inner(target,target));
    // Keep the unit direction rounded before scaling by sin(halfAngle).
    // Reassociating the reciprocal and sine changes the drive error.
    precise float4 desired=float4(0,0,0,1);
    if(angle>=1e-12)
    {
        precise float3 direction=target*(1.0/max(angle,1.17549435e-38));
        desired=float4(direction*sin(angle*0.5),cos(angle*0.5));
    }
    if(mad(desired.w,relative.w,inner(desired.xyz,relative.xyz))<0) desired=-desired;
    return -2.0*product(conjugated(desired),relative).xyz;
}

float4 implicitDrive(Control c,float error,float unit,float reciprocal,out float bias,out float bound)
{
    bias=bound=0;
    if(!any(c.gains.xy>0) || !any(c.gains.zw>0)) return 0;
    // eNONE clears the implicit coefficients but retains the SDK's
    // configured impulse cap when gains and limits are still present.
    bound=c.gains.z*(c.forces!=0?p.gravityDt.w:1.0);
    if(c.driveType==2) return 0;
    float dt=p.tgs!=0?p.stepDt:p.gravityDt.w;
    float stiffness=c.gains.x,damping=c.gains.y,target=c.state.z;
    float a=dt*mad(dt,stiffness,damping);
    precise float b=dt*(damping*target);
    float x=c.driveType==1?1.0/(1+a):(unit>0?1.0/mad(a,unit,1.0):0);
    float scale=c.driveType==1?reciprocal:1.0;
    float initial=mad(dt-p.gravityDt.w,target,error);
    precise float coefficient=stiffness*x*scale*dt;
    precise float speed=x*b*scale;
    bias=p.tgs!=0?coefficient*target:0;
    precise float first=coefficient*initial;
    float velocity=c.driveType==1?mad(coefficient,initial,speed):mad(x,b,first);
    return float4(velocity,coefficient,-x*a*scale,p.tgs!=0?1.0:1.0-x);
}

void makeRow(uint i,Link l,uint k,Control c,float3 armA,float3 armB,float error,float cfm,float friction)
{
    uint j=l.dof+k;
    Pair col=axis(j);
    Pair a=pairOf(float3(0),col.top),b=a;
    if(c.axisId>=3)
    {
        a=pairOf(col.bottom,orderedCross(armA,col.bottom));
        b=pairOf(col.bottom,orderedCross(armB,col.bottom));
    }

    // DOF-aligned impulses project only onto this axis. A spherical
    // joint still needs the full inverse joint matrix on the way back.
    float3 q=0;
    q[k]=-project(col,b);
    Pair z=accumulate(b,readPair(projectionBase(j)+2),q[k]);
    float3 r=offsetOfLink(i,l);
    z.bottom+=orderedCross(r,z.top);
    Pair va=combinedVelocity(l.parent,pairOf(a.top-z.top,a.bottom-z.bottom));
    Pair v=va;
    v.bottom+=orderedCross(v.top,r);
    Pair vb=addPair(v,jointVelocity(l,projectedRhs(l,v,q),(Pair)0));
    // The second angular dot is against the negated child row. CUDA
    // rounds its x product before fusing y and z, unlike the other dots.
    precise float x=vb.top.x*b.bottom.x;
    float angular=mad(vb.top.z,b.bottom.z,mad(vb.top.y,b.bottom.y,x));
    float unit=project(va,a)-(inner(vb.bottom,b.top)+angular);
    float denom=unit+cfm;
    // With two zero velocity deltas there is no motion to constrain.
    // Do not let inf * 0 contaminate the solver. A cancellation with
    // nonzero deltas is not this case and must be reported.
    if(denom==0 && (any(va.top!=0) || any(va.bottom!=0) || any(vb.top!=0) || any(vb.bottom!=0)))
        fail(8);
    float reciprocal=denom==0?0:1.0/denom;
    float bias,bound;
    float4 drive=implicitDrive(c,error,unit,reciprocal,bias,bound);
    float2 limits=c.motionType==1?float2(c.state.x-c.limits.x,c.limits.y-c.state.x):float2(0);
    uint dst=rowBase(j);
    spatial(dst,a.top,a.bottom);
    spatial(dst+2,b.top,b.bottom);
    spatial(dst+4,va.top,va.bottom);
    spatial(dst+6,vb.top,vb.bottom);
    put(dst+8,float4(unit,reciprocal,friction,bound));
    put(dst+9,float4(limits,bias,0));
    put(dst+10,drive);
    scratch[dst+11]=uint4(0);
}

[numthreads(128,1,1)]
void main(uint3 thread:SV_DispatchThreadID)
{
    uint i=thread.x+thread.y*p.rowSize;
    if(i>=p.links) return;
    uint status;
    InterlockedOr(scratch[0].x,0,status);
    if(status!=0) return;
    Link l=links[i];
    if(l.dofs==0) return;
    bool linearJoint=l.flags.y==1;
    uint seen=0;
    float3 target=0;
    bool driven=false;
    for(uint k=0;k<l.dofs;++k)
    {
        Control c=controlAt(l.dof+k);
        if(!valid(c,linearJoint)) { fail(256); return; }
        uint bit=1u<<c.axisId;
        if((seen&bit)!=0) { fail(256); return; }
        seen|=bit;
        if(!linearJoint && c.driveType!=2)
        {
            target[c.axisId]=c.state.y;
            driven=true;
        }
    }
    float3 armA=0,armB=0,angularError=0;
    float4 qa=links[l.parent].rotation,qb=l.rotation;
    if(linearJoint)
    {
        float3 a=asfloat(controls[6*i].xyz),b=asfloat(controls[6*i+2].xyz);
        if(!all(isfinite(a)) || !all(isfinite(b))) { fail(256); return; }
        armA=rotate(qa,a);
        armB=rotate(qb,b);
    }
    else if(l.dofs>1 && driven)
    {
        float4 a=asfloat(controls[6*i+1]),b=asfloat(controls[6*i+3]);
        if(!all(isfinite(a)) || !all(isfinite(b))) { fail(256); return; }
        angularError=sphericalError(frameProduct(qa,a),frameProduct(qb,b),target);
    }
    Pair force=readPair(accelBase(i)+6);
    float magnitude=sqrt(inner(force.top,force.top))+sqrt(inner(force.bottom,force.bottom));
    float friction=magnitude*(controlAt(l.dof).state.w*p.stepDt);
    float cfm=max(read3(responseBase(i)+9).x,read3(responseBase(l.parent)+9).x);
    for(uint k=0;k<l.dofs;++k)
    {
        Control c=controlAt(l.dof+k);
        float error=c.state.y-c.state.x;
        if(l.dofs>1) error=angularError[c.axisId];
        makeRow(i,l,k,c,armA,armB,error,cfm,friction);
    }
}
