// SPDX-License-Identifier: Apache-2.0
#include "TgsFrame.slangh"
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> frames;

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
    if(p.stage==6) {
        // No other invocation writes the inverse in this dispatch. A
        // duplicate node cannot map to both of its distinct slot IDs.
        if(scene[nodeBase(node)].x!=id) InterlockedOr(status[0],16384u);
        // Reproduce the fresh exchange header even on validation failure.
        // The live threshold is the same packed row used by TgsPre/Post.
        // Preserve only the verified node and island counts. Slot.w is
        // always zero and slot zero returned above is the static sentinel.
        uint slot=slotBase(id);
        scene[slot].yz=uint2(0,scene[node*14+3].w);
        scene[slot+1].xy=uint2(0,0);
    } else {
        uint old;
        InterlockedCompareExchange(scene[nodeBase(node)].x,0xffffffffu,id,old);
        if(old!=0xffffffffu) InterlockedOr(status[0],16384u);
    }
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
    // Stage 4 uses the same validation and frame construction, with
    // deactivation reports handled separately by SceneBodies.
    if(p.stage==2 || p.stage==4)
    {
        // Save validation before header generation starts reporting other errors.
        if(id==0 && p.frameStatus!=0) status[p.frameStatus]=status[0];
        if(status[0]!=0) return;
    }
    // The scene controller sets the public velocity to zero on deactivation
    // after the solver has integrated. CUDA includes this velocity change at
    // the next solve. Inactive nodes do not need the usual pre-solve snapshot.
    if(p.stage==2 && p.accelerationInvDt!=0 && id<p.capacity) {
        uint n=nodeBase(id);
        if(scene[n].x==0xffffffffu) {
            scene[n+1]=deactivationDelta(scene[id*14].xyz,p.accelerationInvDt);
            scene[n+2]=deactivationDelta(scene[id*14+1].xyz,p.accelerationInvDt);
        }
    }
    if(id>=p.total) return;
    uint slot=slotBase(id);
    uint node=scene[slot].x;
    if(p.stage==1 || p.stage==6) {
        validate(id,node);
        return;
    }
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
    float4 lin,ang;
    Tensor tx;
    float3 root;
    initialMotion(k,lin,ang,tx,root);
    float4 inv=asfloat(scene[k+3]),q=asfloat(scene[k+7]);
    uint4 meta=scene[k+11];
    uint locks=meta.z&65535,disabled=meta.z>>16;
    float scale=asfloat(scene[k+5].w);
    // Preserve the separate rounded square root before the reciprocal.
    float3 nonzero=max(root,1.17549435e-38);
    Tensor mass=inertia(q,select(root==0,float3(0),1.0/nonzero));
    frames[f]=uint4(scene[k+8].xyz,asuint(float(p.pgs!=0 && (meta.y&64)!=0)));
    frames[f+1]=scene[k+7];
    frames[f+2]=asuint(lin);
    frames[f+3]=asuint(ang);
    frames[f+4]=asuint(float4(tx.x,0));
    frames[f+5]=asuint(float4(tx.y,0));
    frames[f+6]=asuint(float4(tx.z,0));
    frames[f+7]=uint4(scene[k+10].w,meta.w,0,0);
    bodies[b]=asuint(lin);
    // The pre-integration momentum product rounds the X column first.
    precise float3 xTerm=mass.x*ang.x;
    float3 momentum=mad(mass.z,ang.z,mad(mass.y,ang.y,xTerm));
    bodies[b+1]=p.pgs!=0 ? asuint(ang) : asuint(float4(momentum,ang.w));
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
