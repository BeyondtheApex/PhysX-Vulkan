// SPDX-License-Identifier: Apache-2.0
#include "ArticulationMath.slangh"

float3 offsetToParent(uint i)
{
    if(p.local!=0) return read3(velocityBase(i)+2);
    return links[i].rw.xyz;
}
Pair initialVelocity(uint i)
{
    if(p.local!=0) return readPair(velocityBase(i));
    return pairOf(links[i].angular.xyz,links[i].linear.xyz);
}
float jointSpeed(uint j)
{
    if(p.local!=0) return asfloat(scratch[worldBase(j)].w);
    return motion[j].angularSpeed.w;
}
float mass(uint i) { return asfloat(scratch[base(i)].w); }
void savePair(uint dst,Pair v) { spatial(dst,v.top,v.bottom); }
Pair rootAcceleration(uint a,uint i,bool internal)
{
    Matrix inv=readMatrix(inverseBase(a));
    Pair acc=multiplySpatial(inv,readPair(subtreeBase(i)+(internal?11:9)));
    return pairOf(-acc.top,-acc.bottom);
}
Pair childAcceleration(uint i,bool internal)
{
    Link l=links[i];
    Pair parent=readPair(accelBase(l.parent)+(internal?2:0));
    float3 r=offsetToParent(i);
    // The external pass rounds the positive xy products before the FMA.
    float3 delta=orderedCross(parent.top,r);
    if(!internal) delta.xy=orderedCross(-r,parent.top).xy;
    parent.bottom+=delta;
    Pair acc=parent;
    if(internal) acc=addPair(acc,readPair(base(i)+3));
    float3 rhs=0;
    [unroll] for(uint k=0;k<3;++k)
    {
        if(k<l.dofs)
        {
            uint idx=projectionBase(l.dof+k);
            float3 q=read3(idx+5);
            rhs[k]=(internal?q.y:q.x)-project(readPair(idx),parent);
        }
    }
    [unroll] for(uint k=0;k<3;++k)
    {
        if(k<l.dofs)
        {
            uint j=l.dof+k;
            float a=inner(read3(projectionBase(j)+4),rhs);
            float2 prior=float2(0,jointSpeed(j));
            if(internal) prior=asfloat(scratch[jointBase(j)].xy);
            float vel=mad(a,p.gravityDt.w,prior.y);
            put(jointBase(j),float4(prior.x+a,vel,vel,0));
            acc=accumulate(acc,axis(j),a);
        }
    }
    return acc;
}

float3 momentum(Mat inertia,Pair v,float3 r,float3 origin,float m)
{
    return mad(orderedCross(r,v.bottom-origin),m.xxx,apply(inertia,v.top));
}
Mat translate(Mat inertia,float3 r,float m)
{
    // [r]x^T [r]x reuses both rounded x^2 and z^2 on the middle diagonal.
    precise float x2=r.x*r.x,z2=r.z*r.z;
    precise float3 off=-r.xxy*r.yzz;
    Mat s=columns(float3(mad(r.y,r.y,z2),off.x,off.y),
                  float3(off.x,x2+z2,off.z),float3(off.y,off.z,mad(r.y,r.y,x2)));
    return columns(mad(s.x,m.xxx,inertia.x),mad(s.y,m.xxx,inertia.y),mad(s.z,m.xxx,inertia.z));
}
void correctMomentum(Tree t,float4 center,Mat compound,float3 preLinear,float3 postLinear,float3 preAngular)
{
    float3 origin=postLinear*center.w;
    float3 postAngular=0;
    uint end=t.first+t.count;
    for(uint i=t.first;i<end;++i)
    {
        float3 r=links[i].position.xyz-center.xyz;
        postAngular+=momentum(readMat(base(i)),readPair(accelBase(i)+4),r,origin,mass(i));
    }
    precise float len=sqrt(inner(postAngular,postAngular));
    float ratioDelta=len==0?0:mad(sqrt(inner(preAngular,preAngular)),1.0/max(len,1.17549435e-38),-1.0);
    float3 delta=apply(inverseJoint(compound),postAngular*ratioDelta);
    for(uint i=t.first;i<end;++i)
    {
        float3 d=orderedCross(links[i].position.xyz-center.xyz,delta);
        uint vel=accelBase(i)+4;
        spatial(vel,read3(vel)+delta,read3(vel+1)+d);
        postLinear=mad(d,float3(mass(i)),postLinear);
    }
    // Round the tree-wide correction once, before adding it to each link.
    precise float3 linear=(preLinear-postLinear)*center.w;
    for(uint i=t.first;i<end;++i)
    {
        precise float3 corrected=read3(accelBase(i)+5)+linear;
        put(accelBase(i)+5,float4(corrected,0));
    }
}

void transmit(Tree t)
{
    for(uint i=t.first+t.count-1;i>t.first;--i)
    {
        uint dst=accelBase(i);
        Pair acc=addPair(readPair(dst),readPair(dst+2));
        Pair force=readPair(dst+6);
        float4 rot=links[i].rotation;
        float3 inv=links[i].inverseInertiaMass.xyz;
        float3 diag=select(inv==0,float3(0),1.0/select(inv==0,float3(1),inv));
        force.bottom+=rotate(rot,rotateInv(rot,acc.top)*diag);
        force.top=mad(acc.bottom,float3(mass(i)),force.top);
        savePair(dst+6,force);
        force.bottom+=orderedCross(offsetToParent(i),force.top);
        uint parent=accelBase(links[i].parent)+6;
        savePair(parent,addPair(readPair(parent),force));
    }
    spatial(accelBase(t.first)+6,float3(0),float3(0));
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint a=tid.x+p.rowSize*tid.y;
    if(a>=p.trees) return;
    uint status;
    InterlockedOr(scratch[0].x,0,status);
    if(status!=0) return;
    Tree t=trees[a];
    bool fixedRoot=links[t.first].flags.z!=0;
    float4 center=asfloat(scratch[a+1]);
    uint end=t.first+t.count;
    float3 preLinear=0,postLinear=0,preAngular=0;
    Mat compound=(Mat)0;
    for(uint i=t.first;i<end;++i)
    {
        uint dst=accelBase(i);
        Pair acc=(Pair)0;
        Pair vel=(Pair)0;
        if(i!=t.first || !fixedRoot)
        {
            if(i==t.first) acc=rootAcceleration(a,i,false);
            else acc=childAcceleration(i,false);
            vel=accumulate(initialVelocity(i),acc,p.gravityDt.w);
            preLinear=mad(vel.bottom,float3(mass(i)),preLinear);
        }
        savePair(dst,acc);
        savePair(dst+4,vel);
        savePair(dst+6,readPair(base(i)+9));
    }
    float3 origin=preLinear*center.w;
    for(uint i=t.first;i<end;++i)
    {
        uint dst=accelBase(i);
        Pair acc=(Pair)0;
        if(i==t.first)
        {
            if(!fixedRoot) acc=rootAcceleration(a,i,true);
            // The root stores the sum. Child external and internal accelerations
            // remain separate for transmitted force and constraint preparation.
            savePair(dst,addPair(readPair(dst),acc));
        }
        else acc=childAcceleration(i,true);
        savePair(dst+2,acc);
        Pair v=readPair(dst+4);
        if(!fixedRoot)
        {
            float3 r=links[i].position.xyz-center.xyz;
            Mat inertia=readMat(base(i));
            compound=plus(compound,translate(inertia,r,mass(i)));
            preAngular+=momentum(inertia,v,r,origin,mass(i));
        }
        v=accumulate(v,acc,p.gravityDt.w);
        postLinear=mad(v.bottom,float3(mass(i)),postLinear);
        savePair(dst+4,v);
    }
    if(!fixedRoot) correctMomentum(t,center,compound,preLinear,postLinear,preAngular);
    transmit(t);
}
