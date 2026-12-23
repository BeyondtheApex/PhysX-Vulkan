// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_JOINTS
#include "ArticulationMath.slangh"

Mat worldInertia(uint i)
{
    float3 inv=links[i].inverseInertiaMass.xyz;
    float3 diag=select(inv==0,float3(0),1.0/select(inv==0,float3(1),inv));
    float3 x,y,z;
    float4 q=asfloat(scratch[stepBase(i)+1]);
    rotationRows(q,x,y,z);
    if(p.tgs!=0)
    {
        // TGS shares the rounded xy product between the two entries.
        precise float xy=(2*q.x)*q.y;
        x.y=mad(-2*q.z,q.w,xy);
        y.x=mad(2*q.z,q.w,xy);
    }
    precise float3 ax=x*diag,ay=y*diag,az=z*diag;
    float3 c0=float3(inner(ax,x),inner(ax,y),inner(ax,z));
    float3 c1=float3(c0.y,inner(ay,y),inner(ay,z));
    return columns(c0,c1,float3(c0.z,c1.z,inner(az,z)));
}

// In the final PGS pass the y and z squares are reused, while
// the x products contract into the two remaining diagonal entries.
Mat translatedPose(Mat inertia,float3 r,float m)
{
    if(p.tgs!=0) return translate(inertia,r,m);
    precise float y2=r.y*r.y,z2=r.z*r.z;
    precise float3 off=-r.xxy*r.yzz;
    Mat s=columns(float3(y2+z2,off.x,off.y),
                  float3(off.x,mad(r.x,r.x,z2),off.z),float3(off.y,off.z,mad(r.x,r.x,y2)));
    return columns(mad(s.x,m.xxx,inertia.x),mad(s.y,m.xxx,inertia.y),mad(s.z,m.xxx,inertia.z));
}

// Rebuild world velocities using final poses and joint speeds. Consume
// each link's original velocity before overwriting it for its children.
Pair rebuild(uint i)
{
    Link l=links[i];
    Pair v=readPair(accelBase(l.parent)+4);
    float3 r=read3(stepBase(i))-read3(stepBase(l.parent));
    // Round the second product of omega cross r before adding it.
    v.bottom+=orderedCross(v.top,r);
    float4 rot=asfloat(scratch[stepBase(i)+1]);
    for(uint j=l.dof;j<l.dof+l.dofs;++j)
    {
        Pair s=pairOf(rotate(rot,motion[j].angularSpeed.xyz),rotate(rot,motion[j].linear.xyz));
        v=accumulate(v,s,asfloat(scratch[jointBase(j)].y));
    }
    storePair(accelBase(i)+4,v);
    return v;
}
void conserve(uint4 t,float4 center)
{
    uint end=t.x+t.y;
    float3 preLinear=0,posMomentum=0;
    for(uint i=t.x;i<end;++i)
    {
        preLinear=mad(read3(accelBase(i)+5),float3(mass(i)),preLinear);
        posMomentum=mad(read3(stepBase(i)+6),float3(mass(i)),posMomentum);
    }
    float3 preAngular=0,postLinear=0,postCOM=0;
    float3 origin=preLinear*center.w;
    for(uint i=t.x;i<end;++i)
    {
        float m=mass(i);
        Pair v=readPair(accelBase(i)+4);
        preAngular+=momentum(readMat(base(i)),v,links[i].position.xyz-center.xyz,origin,m);
        if(i!=t.x) v=rebuild(i);
        postLinear=mad(v.bottom,m.xxx,postLinear);
        postCOM=mad(read3(stepBase(i)),m.xxx,postCOM);
    }
    postCOM*=center.w;
    origin=postLinear*center.w;
    float3 postAngular=0;
    Mat compound=(Mat)0;
    for(uint i=t.x;i<end;++i)
    {
        float3 r=read3(stepBase(i))-postCOM;
        Mat inertia=worldInertia(i);
        compound=plus(compound,translatedPose(inertia,r,mass(i)));
        postAngular+=momentum(inertia,readPair(accelBase(i)+4),r,origin,mass(i));
    }
    float3 delta=angularCorrection(compound,preAngular,postAngular);
    for(uint i=t.x;i<end;++i)
    {
        float3 d=-orderedCross(read3(stepBase(i))-postCOM,delta);
        uint vel=accelBase(i)+4;
        spatial(vel,read3(vel)+delta,read3(vel+1)+d);
        postLinear=mad(d,float3(mass(i)),postLinear);
    }
    precise float3 linear=(preLinear-postLinear)*center.w;
    // TGS has already accumulated dt-scaled position motion per substep.
    precise float3 predicted=p.tgs!=0?mad(posMomentum,center.www,center.xyz):
                                     mad(posMomentum*center.w,p.gravityDt.www,center.xyz);
    float3 correction=predicted-postCOM;
    for(uint i=t.x;i<end;++i)
    {
        precise float3 corrected=read3(accelBase(i)+5)+linear;
        put(accelBase(i)+5,float4(corrected,0));
        put(stepBase(i),float4(read3(stepBase(i))+correction,0));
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
    if(links[t.x].flags.z==0) conserve(t,asfloat(scratch[a+1]));
    for(uint j=t.z;j<t.z+t.w;++j)
    {
        float4 joint=asfloat(scratch[jointBase(j)]);
        joint.x=mad(joint.y-joint.z,1.0/p.gravityDt.w,joint.x);
        put(jointBase(j),joint);
    }
    if(p.substeps!=0)
    {
        for(uint i=t.x+t.y-1;i>t.x;--i)
        {
            Link l=links[i];
            float3 q;
            Pair projected=parentImpulse(i,l,readPair(base(i)+11),q);
            uint dst=base(l.parent)+11;
            storePair(dst,addPair(readPair(dst),projected));
        }
    }
    scratch[traversalBase(t.x)].w=3;
}
