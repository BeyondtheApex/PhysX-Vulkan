// SPDX-License-Identifier: Apache-2.0
#include "TgsFrame.slangh"
[[vk::binding(2,0)]] StructuredBuffer<float4> velocities;

float energy(float3 lin,float3 ang,float3 inertia,float invMass)
{
    // Crossing a sleep threshold is observable as a discrete scene event.
    precise float e=0.5*mad(inner(ang*ang,inertia),invMass,inner(lin,lin));
    return e;
}

bool sleepCheck(uint k,uint slot,uint node,float3 motion,float3 spin,inout float3 linear,inout float3 angular)
{
    float dt=p.gravityDt.w;
    float4 thresholds=asfloat(scene[k+6]);
    float4 priorLin=asfloat(scene[k+4]),priorAng=asfloat(scene[k+5]);
    float3 inv=asfloat(scene[k+3].xyz);
    float3 inertia=float3(inv.x>0 ? 1.0/inv.x : 1.0,inv.y>0 ? 1.0/inv.y : 1.0,inv.z>0 ? 1.0/inv.z : 1.0);
    float invMass=asfloat(scene[k].w);
    if(invMass==0) invMass=1.0;
    float wc=thresholds.y,freezeTime=priorLin.w,scale=priorAng.w;
    // Retain frozen, GPU and owner bits, clear previous per-frame events.
    uint flags=scene[k+11].y&0xffc1u;
    uint interactions=scene[node].y;
    bool touched=scene[node].z!=0;
    bool stable=p.stabilization!=0;
    bool frozen=false,reset=false;
    float3 accLin=0,accAng=0;
    bool candidate=true;
    if(stable) {
        interactions=min(interactions,10u);
        accLin=motion;
        accAng=spin;
        float e=energy(motion,spin,inertia,invMass);
        candidate=e>=thresholds.z;
        float cluster=touched ? float(interactions) : 0.0;
        freezeTime=max(freezeTime-dt,0.0);
        scale=min(1.0,scale+dt);
        if(e>=cluster*thresholds.x) freezeTime=1.5;
        else if(touched) {
            if(cluster>1.0) {
                float d=mad(-0.5,dt,1.0);
                linear*=d;
                angular*=d;
                scale=mad(0.75,scale,0.025);
            }
            frozen=freezeTime==0 && e<thresholds.x*0.25;
        }
        if(!touched) scale=1.0;
        if(frozen) flags|=(flags&1)!=0 ? 1u : 3u;
        else if((flags&1)!=0) flags=(flags&~1u)|4u;
    }
    const float wakeReset=20.0*0.02;
    if(wc<wakeReset*0.5 || wc<dt) {
        if(!stable) {
            accLin=motion;
            accAng=rotateInv(asfloat(scene[k+7]),spin);
        }
        accLin+=priorLin.xyz;
        accAng+=priorAng.xyz;
        float e=energy(accLin,accAng,inertia,invMass);
        float cluster=float(1u+interactions);
        float threshold=cluster*thresholds.z;
        if(candidate && e>=threshold) {
            float factor=threshold==0.0 ? 2.0 : min(e/threshold,2.0);
            if(wc==0) flags|=8u;
            wc=mad(factor*0.5,wakeReset,dt*(cluster-1.0));
            accLin=accAng=float3(0);
            reset=true;
        }
    }
    if(!reset) wc=max(wc-dt,0.0);
    if(wc==0) {
        flags|=16u;
        accLin=accAng=float3(0);
    }
    scene[k+4]=asuint(float4(accLin,freezeTime));
    scene[k+5]=asuint(float4(accAng,scale));
    scene[k+6].y=asuint(wc);
    scene[k+11].y=flags;
    if((flags&256)==0) {
        scene[k+12]=0;
        scene[k+13]=0;
    }
    scene[slot+1].xy=uint2(asuint(wc),flags);
    return frozen;
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint id=p.start+tid.x+tid.y*p.rowSize;
    if(id>=p.total || status[0]!=0) return;
    uint slot=slotBase(id),index=scene[slot].x;
    uint k=index*14,node=nodeBase(index),b=id*12;
    uint locks=scene[k+11].z&65535;
    float3 x,y,z,initialLin,initialAng,deltaLin,deltaAng;
    float4 a,v;
    if(p.stage==5) {
        // PGS on an isolated rigid island with zero constraints. The
        // initialized increments remain zero over every iteration.
        Tensor tx;
        float4 lin,ang;
        float3 root;
        initialMotion(k,lin,ang,tx,root);
        x=tx.x; y=tx.y; z=tx.z;
        initialLin=lin.xyz; initialAng=ang.xyz;
        deltaLin=deltaAng=float3(0);
        a=v=float4(0);
        uint flags=scene[k+11].y;
        scene[slot].y=((flags&64)!=0 ? 16u : 0u) | ((flags&128)!=0 ? 1024u : 0u);
        scene[slot].z=scene[k+3].w;
    } else {
        x=asfloat(bodies[b+4].xyz); y=asfloat(bodies[b+5].xyz); z=asfloat(bodies[b+6].xyz);
        a=velocities[p.outputBase+id]; v=velocities[p.outputBase+id+p.total];
        initialLin=p.pgs!=0 ? asfloat(bodies[b].xyz) : float3(0);
        initialAng=p.pgs!=0 ? asfloat(bodies[b+1].xyz) : float3(0);
        deltaLin=asfloat(bodies[b+10].xyz);
        deltaAng=asfloat(bodies[b+11].xyz);
    }
    float3 linear=locked(initialLin+a.xyz,locks);
    float3 angular=locked(initialAng+transform(x,y,z,float3(a.w,v.xy)),locks>>3);
    float3 motion=initialLin+locked(deltaLin,locks);
    float3 spin=initialAng+transform(x,y,z,locked(deltaAng,locks>>3));
    float speed=length(spin);
    if(speed>1e7) { spin=normalize(spin)*1e7; speed=1e7; }
    // Commit only after frame validation and solve. The sparse history
    // stays resident even if active slots have changed since last step.
    if(p.islandCounts!=0) scene[node].yz=scene[slot+1].zw;
    bool frozen=sleepCheck(k,slot,node,motion,spin,linear,angular);
    if(!frozen && p.pgs!=0) {
        // Advance once using the snapshot taken before velocity iterations.
        float dt=p.gravityDt.w;
        scene[k+8].xyz=asuint(mad(motion,dt,asfloat(scene[k+8].xyz)));
        if(speed!=0) {
            float angle=dt*speed*0.5;
            float3 u=spin*(sin(angle)/speed);
            float4 q=asfloat(scene[k+7]);
            float4 product=float4(mad(-q.yzx,u.zxy,mad(u.yzx,q.zxy,u*q.w)),
                                  mad(-u.z,q.z,mad(-u.y,q.y,-u.x*q.x)));
            float4 next=mad(q,cos(angle),product);
            float norm2=mad(next.w,next.w,inner(next.xyz,next.xyz));
            scene[k+7]=asuint(next*rsqrt(norm2));
        }
    } else if(!frozen) {
        float4 q=asfloat(scene[k+7]),d=asfloat(bodies[b+2]);
        // Compose the delta in world space, retaining the multiply-add
        // order of each component through normalization.
        float3 sum=mad(d.w,q.xyz,q.w*d.xyz);
        float4 next=float4(mad(-q.yzx,d.zxy,mad(d.yzx,q.zxy,sum)),
                           mad(-d.z,q.z,mad(-d.y,q.y,mad(d.w,q.w,-d.x*q.x))));
        float norm2=mad(next.w,next.w,inner(next.xyz,next.xyz));
        scene[k+7]=asuint(next*rsqrt(norm2));
        scene[k+8].xyz=asuint(asfloat(scene[k+8].xyz)+asfloat(bodies[b+3].xyz));
    }
    scene[k+8].w=0;
    if(p.accelerationInvDt!=0) {
        // Match computeRigidBodyAccelerations after damping, impulses, locks
        // and stabilization. The input payload still has both pre-step velocities.
        precise float3 linDelta=linear-asfloat(scene[k].xyz);
        precise float3 angDelta=angular-asfloat(scene[k+1].xyz);
        scene[node+1]=asuint(float4(linDelta*p.accelerationInvDt,0));
        scene[node+2]=asuint(float4(angDelta*p.accelerationInvDt,0));
    } else {
        scene[node+1]=scene[k];
        scene[node+2]=scene[k+1];
    }
    scene[k].xyz=asuint(linear);
    scene[k+1].xyz=asuint(angular);
}
