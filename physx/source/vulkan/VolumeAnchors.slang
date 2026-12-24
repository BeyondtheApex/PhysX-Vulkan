// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Vertex and tetrahedral constraints from softBodyGM.cu and attachments.cuh.
#include "VolumeGeometry.slangh"
struct Push
{
    uint n,count,row,stage;
    uint tgs,references;
    float dt,bias;
    uint iteration,positions,drivers,nodes,slots;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> state;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> work;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> pins;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> rigidTable;
#include "VolumeScatter.slangh"
#include "VolumeImpulse.slangh"

float4 motion(uint id)
{
    return asfloat(p.tgs!=0?work[1+id]:state[p.n+id]);
}
float response(float4 w,float4 m)
{
    float4 sqw=w*w;
    return fma(sqw.w,m.w,inner(sqw.xyz,m.xyz));
}

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+id.y*p.row;
    if(p.stage==3)
    {
        if(i>=p.drivers) return;
        uint offset=4*p.count+6*i;
        uint flags=pins[offset].w;
        if((flags&0x80000000u)!=0) return;
        float3 v=asfloat(pins[offset+2].xyz);
        if((flags&1)!=0) v.x=0;
        if((flags&2)!=0) v.y=0;
        if((flags&4)!=0) v.z=0;
        pins[offset+4].xyz=asuint(fma(v,p.dt.xxx,asfloat(pins[offset+4].xyz)));
        pins[offset+5].xyz=asuint(fma(asfloat(pins[offset+3].xyz),p.dt.xxx,asfloat(pins[offset+5].xyz)));
        return;
    }
    if(i>=p.count) return;
    uint at=4*i;
    uint4 ids=pins[at];
    if(any(ids>=p.n)) { fail(0x4000000); return; }
    float4 w=asfloat(pins[at+1]);
    uint base=pins[at+2].w;
    uint key=base!=0?pins[base].w:0;
    bool dynamic=(key&0x80000000u)!=0;
    float3 arm=asfloat(pins[at+2].xyz);
    if(base!=0 && (p.stage==0 || (p.stage==2 && !dynamic)))
    {
        float4 q=asfloat(pins[base+1]);
        float3 v=2.f*arm;
        precise float3 term=wedge(q.xyz,v)*q.w;
        precise float3 sum=fma(v,fma(q.w,q.w,-.5f).xxx,term);
        // The link branch in sb_rigidAttachmentPrepareLaunch rounds
        // the axial product and contracts the transverse one instead.
        if(dynamic && pins[base+3].w!=0)
        {
            precise float3 axial=v*fma(q.w,q.w,-.5f);
            sum=fma(wedge(q.xyz,v),q.w.xxx,axial);
        }
        arm=fma(q.xyz,inner(q.xyz,v).xxx,sum);
    }
    uint body=0,row=0,link=0xffffffffu;
    uint cache=4*p.count+6*p.drivers+4*i;
    if(dynamic && p.stage!=1)
    {
        uint node=key&0x7fffffffu;
        uint slot;
        if(!volumeSlot(p.nodes,p.slots,node,pins[base+3].w,slot,link)) { fail(0x4000000); return; }
        body=p.nodes+8*slot;
        row=p.nodes+8*p.slots+2*slot;
    }
    if(p.stage==0)
    {
        float4 a=asfloat(state[ids.x]),b=asfloat(state[ids.y]);
        float4 c=asfloat(state[ids.z]),d=asfloat(state[ids.w]);
        float3 point=combine(a,b,c,d,w).xyz;
        float inv=response(w,float4(a.w,b.w,c.w,d.w));
        precise float3 goal=base!=0?arm+asfloat(pins[base].xyz):arm;
        float3 error=goal-point;
        if(!all(isfinite(error)) || !isfinite(inv)) { fail(0x4000000); return; }
        if(dynamic)
        {
            float mass=asfloat(rigidTable[body].w);
            float3 x=float3(0,arm.z,-arm.y);
            float3 y=float3(-arm.z,0,arm.x);
            float3 z=float3(arm.y,-arm.x,0);
            precise float3 unit=inv.xxx;
            if(link!=0xffffffffu)
            {
                // sb_rigidAttachmentPrepareLaunch keeps the three world
                // moment arms. The tree consumes impulses and torques.
                mass=1.f;
                unit=float3(linkResponse(p.nodes,p.slots,link,float3(1,0,0),x),
                            linkResponse(p.nodes,p.slots,link,float3(0,1,0),y),
                            linkResponse(p.nodes,p.slots,link,float3(0,0,1),z))+inv;
                if(!all(isfinite(unit))) { fail(0x4000000); return; }
            }
            else if(mass!=0)
            {
                x=rotateResponse(body,x);
                y=rotateResponse(body,y);
                z=rotateResponse(body,z);
                unit=float3(sq(x),sq(y),sq(z))+mass+inv;
            }
            pins[cache]=asuint(float4(x,0));
            pins[cache+1]=asuint(float4(y,0));
            pins[cache+2]=asuint(float4(z,0));
            pins[cache+3]=asuint(float4(select(unit>0,1.f/unit,float3(0)),mass));
        }
        pins[at+3]=asuint(float4(error,inv>0?1.f/inv:0));
        return;
    }
    if(p.stage==1)
    {
        [unroll] for(uint j=0;j<4;++j)
            if(w[j]>1.e-3f && asfloat(state[p.n+ids[j]].w)!=0) scatter(ids[j],3,1.f);
        return;
    }
    float4 a=motion(ids.x),b=motion(ids.y),c=motion(ids.z),d=motion(ids.w);
    float4 mass=float4(a.w,b.w,c.w,d.w);
    float4 split;
    [unroll] for(uint j=0;j<4;++j)
    {
        uint hits;
        InterlockedOr(work[1+p.n+ids[j]].w,0,hits);
        split[j]=mass[j]*asfloat(hits);
    }
    float4 prepared=asfloat(pins[at+3]);
    float weighted=response(w,split);
    if(!dynamic && (prepared.w==0 || weighted==0)) return;
    float refs=float(base!=0?pins[base+2].w:p.references);
    precise float correction=fma(refs,response(w,mass),-weighted);
    float3 inverse=prepared.www;
    float invMass=0;
    float3 x=float3(0,arm.z,-arm.y);
    float3 y=float3(-arm.z,0,arm.x);
    float3 z=float3(arm.y,-arm.x,0);
    float3 movement=combine(a,b,c,d,w).xyz;
    float3 speed=0;
    if(base!=0)
    {
        float3 v,omega,dx,da;
        if(dynamic)
        {
            x=asfloat(pins[cache].xyz);
            y=asfloat(pins[cache+1].xyz);
            z=asfloat(pins[cache+2].xyz);
            inverse=asfloat(pins[cache+3].xyz);
            invMass=asfloat(pins[cache+3].w);
            v=asfloat(rigidTable[body+4].xyz);
            omega=asfloat(rigidTable[body+5].xyz);
            dx=asfloat(rigidTable[body+6].xyz);
            da=asfloat(rigidTable[body+7].xyz);
        }
        else
        {
            v=asfloat(pins[base+2].xyz);
            omega=asfloat(pins[base+3].xyz);
            dx=asfloat(pins[base+4].xyz);
            da=asfloat(pins[base+5].xyz);
        }
        if(p.tgs!=0)
        {
            movement-=dx;
            movement-=float3(inner(da,x),inner(da,y),inner(da,z));
        }
        if(p.tgs==0 || p.iteration<p.positions)
            speed=v+float3(inner(omega,x),inner(omega,y),inner(omega,z));
    }
    precise float3 divisor=refs/select(inverse>0,inverse,float3(1))-correction;
    float rate=1.f/p.dt;
    // CUDA contracts the final TGS conversion to velocity with the
    // subtraction of rigid motion. A non-power-of-two substep exposes it.
    precise float3 velocity=p.tgs!=0?fma(fma(-prepared.xyz,p.bias.xxx,movement),rate.xxx,-speed):
                                      fma(-prepared.xyz*p.bias,rate.xxx,movement)-speed;
    precise float3 impulse=select(inverse>0,velocity*(1.f/select(inverse>0,divisor,float3(1))),float3(0));
    precise float3 shift=-impulse*p.dt;
    if(invMass!=0)
    {
        Delta result;
        result.row=row;
        result.linear=impulse*invMass*refs;
        result.angular=fma(z,impulse.zzz,fma(x,impulse.xxx,y*impulse.y))*refs;
        InterlockedAdd(rigidTable[row+1].w,1);
        publish(result);
    }
    if(!all(isfinite(shift))) { fail(0x4000000); return; }
    for(uint j=0;j<4;++j)
    {
        if(split[j]<=0 || w[j]==0) continue;
        float3 dx=shift*(split[j]*w[j]);
        for(uint k=0;k<3;++k) scatter(ids[j],k,dx[k]);
    }
}
