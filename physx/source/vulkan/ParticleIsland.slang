// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
#include "RigidInertia.slangh"
// One lane per active solver slot. Layouts follow TgsFrame, TgsBodies
// and ParticleConstraintBatch. Sparse nodes are only read at setup.
struct Push
{
    uint total,start,capacity,outputBase,pgs,width,stage;
#ifdef PX_VOLUME_ISLAND
    uint slots;
#endif
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> table;
[[vk::binding(1,0)]] StructuredBuffer<uint4> inputData;
[[vk::binding(2,0)]] RWStructuredBuffer<float4> values;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.width;
    if(i>=p.total) return;
    uint a=p.capacity+8*i;
    if(p.stage==0)
    {
        // This table was cleared, including the static slot, before setup.
        if(i==0 || status[0]!=0) return;
        uint node=inputData[17*p.capacity+2*i].x;
        // TgsPre validated uniqueness and bounds before this dispatch.
        if(node>=p.capacity) return;
        table[node]=uint4(i,1,0xffffffffu,0);
        uint j=8*i;
        table[a]=asuint(float4(values[j].xyz,i<p.start?0.0f:values[j+2].w));
        if(i>=p.start)
        {
#ifdef PX_VOLUME_ISLAND
            // The surface pass reconstructs Direct shape poses from the same
            // mass-frame snapshot as the solver. Keep the quaternion in unused
            // lanes of the sparse entry and the three inverse inertia columns.
            float4 q=values[j+1];
            table[node].w=asuint(q.w);
            table[a+1]=asuint(float4(values[j+4].xyz,q.x));
            table[a+2]=asuint(float4(values[j+5].xyz,q.y));
            table[a+3]=asuint(float4(values[j+6].xyz,q.z));
#else
            table[a+1]=asuint(values[j+4]);
            table[a+2]=asuint(values[j+5]);
            table[a+3]=asuint(values[j+6]);
#endif
            if(p.pgs!=0)
            {
                // CUDA preIntegration stores sqrt(I) * omega for particle
                // projections. Keep it in the scratch vector padding across
                // writeBack, which replaces the motion snapshot.
                precise float3 root=sqrt(asfloat(inputData[14*node+3].xyz));
                float3 invRoot=select(root==0,float3(0),1.f/max(root,1.17549435e-38f));
                Tensor mass=inertia(values[j+1],invRoot);
                float3 omega=values[j+3].xyz;
#ifdef PX_VOLUME_ISLAND
                float3 initial=transform(mass.x,mass.y,mass.z,omega);
#else
                precise float3 xTerm=mass.x*omega.x;
                float3 initial=mad(mass.z,omega.z,mad(mass.y,omega.y,xTerm));
#endif
                table[a+4].w=asuint(initial.x);
                table[a+5].w=asuint(initial.y);
                table[a+6].w=asuint(initial.z);
            }
        }
        return;
    }
    uint j=p.outputBase+i;
#ifdef PX_VOLUME_ISLAND
    if(p.stage==1 || p.stage==4)
#else
    if(p.stage==1)
#endif
    {
        if(i==0 || status[0]!=0) return;
#ifdef PX_VOLUME_ISLAND
        uint sums=p.capacity+8*p.slots+2*i;
        if(p.stage==1)
        {
            table[sums]=0;
            table[sums+1]=0;
        }
#endif
        float4 x=values[j],y=values[j+p.total],z=values[j+2*p.total];
        float3 linear=x.xyz,angular=float3(x.w,y.xy);
        if(p.pgs!=0)
        {
            // PGS iterates velocity increments. Add the initial velocity
            // only for projection, never subtract it from the solved result.
            linear+=asfloat(inputData[12*i].xyz);
            angular+=i<p.start?asfloat(inputData[12*i+1].xyz):
                asfloat(uint3(table[a+4].w,table[a+5].w,table[a+6].w));
        }
        table[a+4].xyz=asuint(linear);
        table[a+5].xyz=asuint(angular);
        table[a+6].xyz=asuint(float3(y.zw,z.x));
        table[a+7]=asuint(float4(z.yzw,0));
        return;
    }
    if(i<p.start) return;
#ifdef PX_VOLUME_ISLAND
    uint sums=p.capacity+8*p.slots+2*i;
    uint4 summed=table[sums];
    // Attachment impulses are applied before solving contacts. The latter
    // retain the independently counted normal constraints in summed.w.
    if(p.stage==3) summed.w=table[sums+1].w;
    if(summed.w==0) return;
    float4 lin=float4(asfloat(summed.xyz),float(summed.w));
    float3 ang=asfloat(table[sums+1].xyz);
    if(p.stage==3)
    {
        table[sums].xyz=0;
        table[sums+1]=0;
    }
#else
    float4 lin=asfloat(inputData[2*i]);
    if(lin.w==0) return;
    float3 ang=asfloat(inputData[2*i+1].xyz);
#endif
    float4 x=values[j],y=values[j+p.total];
    float scale=1.f/max(1.f,lin.w);
    float3 v=fma(lin.xyz,scale.xxx,x.xyz);
    float3 w=fma(ang,scale.xxx,float3(x.w,y.xy));
#ifdef PX_VOLUME_ISLAND
    // FEM uses accumulateDeltaVRigidSecondLaunch. Only TGS angular X
    // is scaled before adding to the packed linear vector's W lane.
    if(p.pgs==0)
    {
        precise float wx=x.w+ang.x*scale;
        w.x=wx;
    }
#endif
    if(!all(isfinite(v)) || !all(isfinite(w)))
    {
        uint old;
        InterlockedOr(status[0],0x04000000u,old);
        return;
    }
    // Leave displacement intact. TgsBodies alone integrates the final
    // velocity after the static constraints and saves pre-velocity motion.
    values[j]=float4(v,w.x);
    values[j+p.total]=float4(w.yz,y.zw);
}
