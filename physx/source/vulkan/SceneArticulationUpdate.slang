// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
struct Params
{
    uint count,capacity,indices,status;
    uint trees,output,input,width;
    uint automatic,stage;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> indices;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> packet;

float4 conjQ(float4 q) { return float4(-q.xyz,q.w); }
float4 relativeProduct(float4 a,float4 b)
{
    precise float x=a.x*b.x;
    float w=mad(-a.z,b.z,mad(-a.y,b.y,mad(a.w,b.w,-x)));
    precise float3 v=mad(b.www,a.xyz,a.www*b.xyz);
    v=mad(a.yzx,b.zxy,v);
    v=mad(-b.yzx,a.zxy,v);
    return float4(v,w);
}
float4 normalizedQ(float4 q)
{
    return q*rsqrt(mad(q.w,q.w,inner(q.xyz,q.xyz)));
}

// Each tree owns a disjoint interval in topological order. No shared
// memory limit on depth and no subgroup size or forward-progress assumption.
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint k=tid.x+tid.y*p.width;
    if(p.stage!=0)
    {
        if(k==0 && p.status!=0xffffffffu)
            data[p.status]=packet[0].x | (packet[0].y!=0?1u<<27:0);
        return;
    }
    if(k>=p.count) return;
    uint id=k;
    if(p.automatic==0) id=indices[p.indices+k];
    if(id>=p.capacity) { InterlockedOr(packet[0].x,1u<<24); return; }
    uint head=p.trees+id;
    if(p.automatic!=0 && packet[head].w==0) return;
    uint first=packet[head].x,count=packet[head].y;
    if(count==0) { InterlockedOr(packet[0].x,1u<<24); return; }
    uint old;
    InterlockedCompareExchange(packet[head].z,0u,1u,old);
    if(old!=0) { InterlockedOr(packet[0].x,1u<<25); return; }
    if(packet[head].w==0) return;
    bool pose=p.automatic==0 || (packet[head].w&1)!=0;
    if(!pose) return;
    packet[1+first].x=first+1;
    for(uint i=first+1;i<first+count;++i)
    {
        uint src=p.input+8*i,dst=p.output+8*i;
        uint4 info=packet[src];
        uint parent=p.output+8*info.x;
        float3 offset=asfloat(packet[src+1].xyz);
        float4 qa=asfloat(packet[src+2]);
        float3 arm=-asfloat(packet[src+3].xyz);
        float4 qb=asfloat(packet[src+4]);
        uint3 axes=packet[src+5].xyz;
        float3 positions=asfloat(packet[src+6].xyz);
        float3 velocities=asfloat(packet[src+7].xyz);
        float3 u[3]={float3(0),float3(0),float3(0)};
        for(uint j=0;j<info.y;++j)
        {
            float3 basis=0;
            basis[axes[j]%3]=1;
            u[j]=normalize(rotate(qb,basis));
        }
        float4 rel=normalizedQ(product(qb,conjQ(qa)));
        if(info.z>=2)
        {
            precise float angle=-positions.x;
            precise float3 axis=u[0];
            if(info.z==4)
            {
                float3 v=0;
                for(uint j=0;j<info.y;++j) v=mad(u[j],-positions[j],v);
                angle=sqrt(inner(v,v));
                axis=angle<1e-10?float3(0):v*(1.0/max(angle,1.17549435e-38));
                if(angle<1e-10) angle=0;
            }
            precise float4 turn=float4(axis*sin(.5*angle),cos(.5*angle));
            if(turn.w<0) turn=-turn;
            rel=normalizedQ(relativeProduct(turn,rel));
        }
        float3 r=rotate(rel,offset)+arm;
        if(info.z==1) r=mad(u[0],positions.x,r);
        float4 q=normalizedQ(relativeProduct(asfloat(packet[parent]),conjQ(rel)));
        float3 base=asfloat(packet[parent+1].xyz);
        precise float3 pos=base+rotate(q,r);
        if(!all(isfinite(q)) || !all(isfinite(pos))) InterlockedOr(packet[0].x,1u<<26);
        packet[dst]=asuint(q);
        packet[dst+1]=uint4(asuint(pos),0);
        packet[1+i].x=i+1;
        if(p.automatic==0)
        {
            float3 omega=asfloat(packet[parent+4].xyz);
            float3 linear=asfloat(packet[parent+5].xyz)+orderedCross(omega,pos-base);
            for(uint j=0;j<info.y;++j)
            {
                bool angular=axes[j]<3;
                float3 m=angular?orderedCross(u[j],arm):u[j];
                if(angular) omega=mad(rotate(q,u[j]),velocities[j],omega);
                linear=mad(rotate(q,m),velocities[j],linear);
            }
            if(!all(isfinite(omega)) || !all(isfinite(linear))) InterlockedOr(packet[0].x,1u<<26);
            packet[dst+4]=uint4(asuint(omega),0);
            packet[dst+5]=uint4(asuint(linear),0);
        }
    }
}
