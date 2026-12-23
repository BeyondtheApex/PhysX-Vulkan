// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
struct Body {
    float4 linearVelocity, angularVelocity, rotation, deltaScale;
    float4 inertia0, inertia1, inertia2, externalLinear, externalAngular;
    uint4 flags;
    float4 motionLinear, motionAngular;
};
struct Params {
    uint total, start, slabs, outputBase;
    uint averageBase, op, rowSize;
    float invDt;
    float4 gravityDt;
    uint ringSize,jointBase,pgs;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> v;
[[vk::binding(1,0)]] StructuredBuffer<uint> refs;
[[vk::binding(2,0)]] RWStructuredBuffer<Body> bodies;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;

float3 locked(float3 value, uint mask)
{
    return float3((mask&1)!=0 ? 0.0 : value.x, (mask&2)!=0 ? 0.0 : value.y, (mask&4)!=0 ? 0.0 : value.z);
}

float3 solverAcceleration(uint id, float3 accel)
{
    float3 x = bodies[id].inertia0.xyz;
    float3 y = bodies[id].inertia1.xyz;
    float3 z = bodies[id].inertia2.xyz;
    // PxMat33::getDeterminant uses x dot (y cross z). Preserve which
    // product rounds first. Reassociation can switch the singular branch
    // when the body has a zero principal moment and a rotated mass frame.
    precise float3 yz=y.zxy*z.yzx;
    float3 r=mad(y.yzx,z.zxy,-yz);
    precise float det=mad(x.z,r.z,mad(x.y,r.y,x.x*r.x));
    if (det == 0.0) return accel; // PxMat33::getInverse returns identity.
    float scale = 1.0 / det;
    precise float3 xz=x.zzy*z.yxx,xy=x.zzy*y.yxx;
    float3 second=mad(x.yxx,z.zzy,-xz)*float3(-1,1,-1);
    float3 third=mad(x.yxx,y.zzy,-xy)*float3(1,-1,1);
    precise float3 a=r*scale,b=second*scale,c=third*scale;
    return float3(inner(a,accel),inner(b,accel),inner(c,accel));
}

void accelerate(uint id, uint dst, uint stride)
{
    float3 lin = bodies[id].externalLinear.xyz;
    float3 ang = bodies[id].externalAngular.xyz;
    bool hasAng = any(ang != 0.0);
    if (bodies[id].flags.y != 0 && !any(lin != 0.0) && !hasAng) return;
    uint locks = bodies[id].flags.x;
    float4 a = v[dst];
    float dt = p.gravityDt.w;
    // The SDK gates the complete pass on disableGravity and external forces.
    // Gravity within the pass is weighted by the supplied acceleration scale.
    float3 g = p.gravityDt.xyz * dt;
    precise float3 next = a.xyz + (bodies[id].deltaScale.w*g + lin*dt);
    a.xyz = locked(next,locks);
    if (hasAng) {
        float4 b = v[dst+stride];
        float3 result = mad(solverAcceleration(id,ang),float3(dt),float3(a.w,b.xy));
        float3 omega = locked(result,locks>>3);
        a.w = omega.x;
        v[dst+stride] = float4(omega.yz,b.zw);
    }
    v[dst] = a;
}

void integrate(uint id, uint dst)
{
    uint locks = bodies[id].flags.x;
    float4 a = v[dst], b = v[dst+p.total], c = v[dst+2*p.total];
    float3 ang = float3(a.w,b.xy);
    float3 omega = ang;
    if (id >= p.start)
        omega = mad(bodies[id].inertia2.xyz,ang.z,
                    mad(bodies[id].inertia0.xyz,ang.x,bodies[id].inertia1.xyz*ang.y));
    omega = locked(omega,locks>>3);
    float dt = p.gravityDt.w;
    precise float3 delta = locked(a.xyz,locks)*dt;
    b.zw += delta.xy;
    c.x += delta.z;
    // The solver accumulates untransformed angular velocity for motion writeback.
    c.yzw = mad(ang,float3(dt),c.yzw);
    v[dst+p.total] = b;
    v[dst+2*p.total] = c;
    bodies[id].deltaScale.xyz += delta;
    float w2 = dot(omega,omega);
    if (w2 != 0.0) {
        // Preserve exact angular speed for rotation around a single axis.
        // A rounded sqrt(x*x) can perturb the next contact's anchor error.
        float3 absolute=abs(omega);
        float greatest=max(absolute.x,max(absolute.y,absolute.z));
        bool axial=uint(absolute.x!=0)+uint(absolute.y!=0)+uint(absolute.z!=0)==1;
        float w=axial ? greatest : sqrt(w2);
        float angle = w*0.5*dt;
        float3 u = omega*(sin(angle)/w);
        float4 q = bodies[id].rotation;
        // Multiply (u,0) by q and add q*cos(angle) in the same component
        // order as the frame composition. Normalize after every substep.
        float4 product=float4(mad(-q.yzx,u.zxy,mad(u.yzx,q.zxy,u*q.w)),
                              mad(-u.z,q.z,mad(-u.y,q.y,-u.x*q.x)));
        float4 next=mad(q,cos(angle),product);
        float norm2=mad(next.w,next.w,mad(next.z,next.z,mad(next.x,next.x,next.y*next.y)));
        bodies[id].rotation=next*rsqrt(norm2);
    }
}

[numthreads(128,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x+tid.y*p.rowSize;
    uint slots = (p.total-p.start)*p.slabs;
    if (p.op == 7) {
        if (i >= slots) return;
        uint expected = refs[i] == 0xffffffffu ? 0u : i+1;
        if (expected!=0 && p.ringSize>1) {
            uint base=i-i%p.slabs;
            uint first=base+(i%p.slabs)/p.ringSize*p.ringSize;
            uint end=min(first+p.ringSize,base+p.slabs);
            uint prev=i;
            do {
                prev=prev==first ? end-1 : prev-1;
            } while(prev!=i && refs[prev]==0xffffffffu);
            expected=prev+1;
        }
        if (status[1+p.averageBase/3+i] != expected) InterlockedOr(status[0],32u);
        return;
    }
    if (p.op == 0 || p.op == 6) {
        if (i >= slots) return;
        uint dst = refs[i];
        if (dst == 0xffffffffu) return;
        // The input batches are disjoint from averaging and accumulated output.
        // Each batch tile has 32 owners and three vectors per owner.
        if (dst >= p.averageBase || dst%96 >= 32) {
            InterlockedOr(status[0],1u);
            return;
        }
        uint old;
        if (p.op == 6) {
            InterlockedCompareExchange(status[1+(dst/96)*32+dst%32],0u,i+1,old);
            if (old != 0) InterlockedOr(status[0],2u);
            return;
        }
        uint bit = 1u << (dst%32);
        InterlockedOr(status[1+dst/96],bit,old);
        if ((old & bit) != 0) InterlockedOr(status[0],2u);
        return;
    }
    if (status[0] != 0) return;
    if (p.op == 4 || (p.op == 2 && i >= p.total)) {
        uint slot = p.op == 4 ? i : i-p.total;
        if (slot >= slots) return;
        uint dst = refs[slot];
        if (dst == 0xffffffffu) return;
        uint id = p.start+slot/p.slabs;
        if (p.op == 2) accelerate(id,dst,32);
        else {
            uint src = p.outputBase+id;
            v[dst] = v[src];
            v[dst+32] = v[src+p.total];
            v[dst+64] = v[src+2*p.total];
        }
        return;
    }
    if (i >= p.total) return;
    uint outIdx = p.outputBase+i;
    if (p.op == 1) {
        // PGS iterates velocity increments. Prescribed endpoint motion is
        // already projected into the constraint targets during preparation.
        float3 angular = p.pgs!=0 ? float3(0) : bodies[i].angularVelocity.xyz;
        v[outIdx] = p.pgs!=0 ? float4(0) : float4(bodies[i].linearVelocity.xyz,angular.x);
        v[outIdx+p.total] = float4(angular.yz,0.0,0.0);
        v[outIdx+2*p.total] = 0.0;
    }
    if ((p.op == 2 || p.op == 8) && i >= p.start) accelerate(i,outIdx,p.total);
    if (p.op == 3 && i != 0) integrate(i,outIdx);
    // Coalesced snapshots for joint lanes keep the descriptor count at four.
    // Inertia is immutable throughout a solve, delta rotation is not.
    if(p.pgs==0 && p.jointBase!=0 && (p.op==1 || p.op==3)) {
        if(i<p.start) {
            uint kin=p.jointBase+13*(p.total-p.start)+4*i;
            [unroll] for(uint k=0;k<4;k++) status[kin+k]=asuint(bodies[i].rotation[k]);
            return;
        }
        uint dst=p.jointBase+i-p.start,stride=p.total-p.start;
        [unroll] for(uint k=0;k<4;k++) status[dst+k*stride]=asuint(bodies[i].rotation[k]);
        if(p.op==1) {
            [unroll] for(uint j=0;j<3;j++) {
                status[dst+(4+j)*stride]=asuint(bodies[i].inertia0[j]);
                status[dst+(7+j)*stride]=asuint(bodies[i].inertia1[j]);
                status[dst+(10+j)*stride]=asuint(bodies[i].inertia2[j]);
            }
        }
    }
    if (p.op == 5 && i >= p.start) {
        float4 b = v[outIdx+p.total], c = v[outIdx+2*p.total];
        if(p.pgs!=0) {
            float4 a=v[outIdx];
            bodies[i].motionLinear=float4(a.xyz,0);
            bodies[i].motionAngular=float4(a.w,b.xy,0);
            return;
        }
        bodies[i].motionLinear = float4(b.zw,c.x,0.0)*p.invDt;
        bodies[i].motionAngular = float4(c.yzw,0.0)*p.invDt;
    }
}
