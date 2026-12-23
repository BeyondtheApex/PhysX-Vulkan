// SPDX-License-Identifier: Apache-2.0
#include "TgsFrame.slangh"
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> frames;

struct Tensor { float3 x,y,z; };
Tensor inertia(float4 q,float3 diagonal)
{
    float3 d=2.0*q.xyz;
    // Match PxMat33(q), keeping the two diagonal subtractions in order.
    // Form each signed cross term with the same rounded w product.
    float3 oneMinus=mad(-d,q.xyz,float3(1));
    float3 scaled=d.zyx*q.www;
    float3 plus=mad(d.xxy,q.yzz,scaled);
    float3 minus=mad(d.xxy,q.yzz,-scaled);
    float3 rx=float3(mad(-d.z,q.z,oneMinus.y),minus.x,plus.y);
    float3 ry=float3(plus.x,mad(-d.z,q.z,oneMinus.x),minus.z);
    float3 rz=float3(minus.y,plus.z,mad(-d.y,q.y,oneMinus.x));
    Tensor t;
    t.x=float3(inner(diagonal*rx,rx),inner(diagonal*rx,ry),inner(diagonal*rx,rz));
    t.y=float3(t.x.y,inner(diagonal*ry,ry),inner(diagonal*ry,rz));
    t.z=float3(t.x.z,t.y.z,inner(diagonal*rz,rz));
    return t;
}
float3 safeInverse(float3 v)
{
    return float3(v.x==0 ? 0 : 1.0/v.x,v.y==0 ? 0 : 1.0/v.y,v.z==0 ? 0 : 1.0/v.z);
}
float3 limit(float3 v,float maxSquared)
{
    float sq=inner(v,v);
    if(sq>maxSquared) v*=sqrt(maxSquared/sq);
    return v;
}
float3 gyroscopic(float4 q,float3 omega,float3 inverse,float dt)
{
    float3 local=rotateInv(q,omega);
    float3 momentum=safeInverse(inverse)*local;
    float3 next=mad(-cross(local,momentum),dt,momentum);
    float denom=sqrt(inner(next,next));
    next*=denom>0.0 ? sqrt(inner(momentum,momentum))/denom : 0.0;
    return omega+rotate(q,mad(inverse,next,-local));
}
void validate(uint id,uint node)
{
    if(id==0) {
        if(node!=0xffffffffu) InterlockedOr(status[0],16384u);
        return;
    }
    if(node>=p.capacity) {
        InterlockedOr(status[0],16384u);
        return;
    }
    uint old;
    InterlockedCompareExchange(scene[nodeBase(node)].x,0xffffffffu,id,old);
    if(old!=0xffffffffu) InterlockedOr(status[0],16384u);
    if(id<p.start) return;
    uint k=node*14;
    float4 limits=asfloat(scene[k+2]);
    float4 inv=asfloat(scene[k+3]);
    float4 linear=asfloat(scene[k]);
    float4 q=asfloat(scene[k+7]);
    if(any(inv<0) || !all(isfinite(inv)) || any(limits<0) || !all(isfinite(limits)) ||
       !all(isfinite(q)) || abs(dot(q,q)-1.0)>0.02 ||
       !all(isfinite(linear)) || linear.w<0 || !all(isfinite(asfloat(scene[k+1]))) ||
       !all(isfinite(asfloat(scene[k+4]))) || !all(isfinite(asfloat(scene[k+5]))) ||
       !all(isfinite(asfloat(scene[k+6].xyz))) || !isfinite(asfloat(scene[k+10].w)) ||
       !isfinite(asfloat(scene[k+11].w)) ||
       !all(isfinite(asfloat(scene[k+8].xyz))) || !all(isfinite(asfloat(scene[k+12].xyz))) ||
       !all(isfinite(asfloat(scene[k+13].xyz)))) InterlockedOr(status[0],32768u);
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint id=tid.x+tid.y*p.rowSize;
    if(p.stage==0) {
        if(id<p.capacity) scene[nodeBase(id)].x=0xffffffffu;
        return;
    }
    // The scene controller sets the public velocity to zero on deactivation
    // after the solver has integrated. CUDA includes this velocity change at
    // the next solve. Inactive nodes do not need the usual pre-solve snapshot.
    if(p.stage==2 && p.accelerationInvDt!=0 && id<p.capacity) {
        uint n=nodeBase(id);
        if(scene[n].x==0xffffffffu) {
            precise float3 linear=(float3(0)-asfloat(scene[id*14].xyz))*p.accelerationInvDt;
            precise float3 angular=(float3(0)-asfloat(scene[id*14+1].xyz))*p.accelerationInvDt;
            scene[n+1]=asuint(float4(linear,0));
            scene[n+2]=asuint(float4(angular,0));
        }
    }
    if(id>=p.total) return;
    uint slot=slotBase(id);
    uint node=scene[slot].x;
    if(p.stage==1) {
        validate(id,node);
        return;
    }
    // Save validation before header generation starts reporting other errors.
    if(id==0 && p.frameStatus!=0) status[p.frameStatus]=status[0];
    if(status[0]!=0) return;
    uint f=id*8,b=id*12;
    for(uint j=0;j<12;++j) bodies[b+j]=0;
    bodies[b+2]=asuint(float4(0,0,0,1));
    if(id<p.start) {
        // initStaticKinematics copies world velocities; inertia stays zero.
        bodies[b]=frames[f+2];
        bodies[b+1]=frames[f+3];
        bodies[b+9].x=frames[f+7].w;
        return;
    }
    uint k=node*14;
    float4 lin=asfloat(scene[k]),ang=asfloat(scene[k+1]);
    float4 limits=asfloat(scene[k+2]);
    float4 inv=asfloat(scene[k+3]);
    float scale=asfloat(scene[k+5].w);
    float4 q=asfloat(scene[k+7]);
    uint4 meta=scene[k+11];
    uint locks=meta.z&65535,disabled=meta.z>>16;
    float dt=p.gravityDt.w;
    if(p.substepForces==0) {
        float3 gravity=disabled==0 ? p.gravityDt.xyz*scale*dt : float3(0);
        precise float3 next=lin.xyz+mad(asfloat(scene[k+12].xyz),dt,gravity);
        lin.xyz=next;
        ang.xyz=mad(asfloat(scene[k+13].xyz),dt,ang.xyz);
    }
    float2 damping=max(mad(-limits.zw,dt,float2(1.0)),0.0);
    lin.xyz=locked(limit(lin.xyz*damping.x,limits.x),locks);
    ang.xyz=locked(limit(ang.xyz*damping.y,limits.y),locks>>3);
    precise float3 root=sqrt(inv.xyz);
    Tensor tx=inertia(q,root);
    // Preserve the separate rounded square root before the reciprocal.
    float3 nonzero=max(root,1.17549435e-38);
    Tensor mass=inertia(q,select(root==0,float3(0),1.0/nonzero));
    if((meta.y&128)!=0) ang.xyz=gyroscopic(q,ang.xyz,inv.xyz,dt);
    frames[f]=uint4(scene[k+8].xyz,asuint(float(p.pgs!=0 && (meta.y&64)!=0)));
    frames[f+1]=scene[k+7];
    frames[f+2]=asuint(lin);
    frames[f+3]=asuint(ang);
    frames[f+4]=asuint(float4(tx.x,0));
    frames[f+5]=asuint(float4(tx.y,0));
    frames[f+6]=asuint(float4(tx.z,0));
    frames[f+7]=uint4(scene[k+10].w,meta.w,0,0);
    bodies[b]=asuint(lin);
    bodies[b+1]=p.pgs!=0 ? asuint(ang) : asuint(float4(transform(mass.x,mass.y,mass.z,ang.xyz),ang.w));
    bodies[b+3].w=asuint(scale);
    bodies[b+4]=frames[f+4];
    bodies[b+5]=frames[f+5];
    bodies[b+6]=frames[f+6];
    bodies[b+7]=scene[k+12];
    bodies[b+8]=scene[k+13];
    bodies[b+9]=uint4(locks,disabled,0,0);
    scene[slot].y=((meta.y&64)!=0 ? 16u : 0u) | ((meta.y&128)!=0 ? 1024u : 0u);
    scene[slot].z=asuint(inv.w);
}
