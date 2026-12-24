// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// FEMCloth.cu and FEMClothExternalSolve.cu, motion and contact history.
struct Push
{
    uint n,flags,steps,reserved;
    float gx,gy,gz,dt;
    float damping,limit,rest,offset;
    float settle,sleep,drag,reset;
    uint stage,row,forced;
    float step;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
// Positions, velocities, accumulated displacements, previous contact query
// and previous substep. The two history arrays have different w semantics.
[[vk::binding(0,0)]] RWStructuredBuffer<float4> state;
// Error, active, sweep, request, vertex/triangle and edge counts, wake, mask.
[[vk::binding(1,0)]] RWStructuredBuffer<uint> status;
float square(float3 v) { return fma(v.z,v.z,fma(v.x,v.x,v.y*v.y)); }
float3 gravity() { return float3(p.gx,p.gy,p.gz); }
float3 accelerate(float3 v,float dt)
{
    if((p.flags&8)==0) v=fma(gravity(),dt.xxx,v);
    precise float damping=1.f-min(1.f,p.damping*dt);
    return v*damping;
}
void fail(uint mask) { InterlockedOr(status[0],mask); }
float3 clampSpeed(float3 v)
{
    float limit=p.limit<0?.8f*p.rest/p.dt:p.limit;
    float m=square(v);
    if(limit<3.402823466e38f && limit*limit<m) v*=limit*(1.f/max(sqrt(m),1.17549435e-38f));
    return v;
}
void pre(uint i,float4 x,float4 vel)
{
    bool tgs=(p.flags&1)!=0,adaptive=(p.flags&2)!=0,every=(p.flags&4)!=0;
    if(i==0)
    {
        status[3]=tgs?0:1;
        if(!adaptive) { status[4]=0; status[5]=0; }
    }
    float3 v=vel.xyz;
    if(!every && x.w!=0) v=accelerate(v,p.dt);
    if(adaptive)
    {
        // Include the external step even when gravity is disabled, matching
        // the conservative bound. Positive floats have unsigned bit order.
        float speed=sqrt(square(every?fma(gravity(),p.dt.xxx,v):v))*p.dt;
        if(!isfinite(speed)) fail(2);
        else InterlockedMax(status[2],asuint(speed));
    }
    float3 dx=0;
    if(!tgs)
    {
        v=clampSpeed(v);
        dx=v*p.dt;
        x.xyz+=dx;
        state[i]=x;
        state[3*p.n+i]=float4(x.xyz,1);
    }
    if(!all(isfinite(x)) || !all(isfinite(v)) || !all(isfinite(dx))) fail(4);
    state[p.n+i]=float4(v,x.w);
    state[2*p.n+i]=float4(dx,x.w);
}
void advance(uint i,float4 x,float4 vel)
{
    float4 d=state[2*p.n+i],prev=state[3*p.n+i];
    bool adaptive=(p.flags&2)!=0;
    if(i==0 && !adaptive)
    {
        status[3]=p.forced;
        if(p.forced!=0) { status[4]=0; status[5]=0; }
    }
    if((p.flags&4)!=0 && x.w!=0) vel.xyz=accelerate(vel.xyz,p.step);
    x.xyz=fma(vel.xyz,p.step.xxx,x.xyz);
    d.xyz=fma(vel.xyz,p.step.xxx,d.xyz);
    if(p.limit<3.402823466e38f && prev.w==1)
    {
        float limit=p.limit<0?.8f*p.rest:p.limit*p.step;
        float3 path=x.xyz-state[4*p.n+i].xyz;
        float m=square(path);
        if(m>limit*limit)
        {
            float scale=sqrt((limit*limit)/m)-1.f;
            // The same rounded displacement also drives velocity correction.
            precise float3 correction=scale*path;
            x.xyz+=correction;
            d.xyz+=correction;
            vel.xyz=fma(correction,(1.f/p.step).xxx,vel.xyz);
        }
    }
    if(!all(isfinite(x)) || !all(isfinite(vel)) || !all(isfinite(d))) fail(8);
    state[i]=state[4*p.n+i]=x;
    state[p.n+i]=vel;
    state[2*p.n+i]=d;
    if(p.forced!=0) state[3*p.n+i]=float4(x.xyz,1);
    if(adaptive && (prev.w!=1 || square(x.xyz-prev.xyz)>p.offset*p.offset))
        InterlockedOr(status[3],1);
}
void finalize(uint i,float4 x,float4 v)
{
    if(x.w==0) return;
    float3 d=state[2*p.n+i].xyz;
    float m=square(d);
    float settle=p.settle*p.dt,sleep=p.sleep*p.dt;
    float scale=1.f;
    if(m<settle*settle) scale=1.f-min(1.f,p.drag*p.dt);
    if(m>=settle*settle || m>=sleep*sleep) InterlockedOr(status[1],1);
    if((p.flags&16)!=0)
    {
        float a=square(d*(1.f/p.dt)),b=square(v.xyz);
        if(a<b) v.xyz*=sqrt(a/b);
    }
    v.xyz*=scale;
    if(!all(isfinite(v)) || !isfinite(m)) fail(16);
    state[p.n+i]=v;
}
// PGS broad phase sees the pre-integrated positions. Reduce once per workgroup
// before merging ordered floating-point keys across the dispatch.
groupshared float3 low[128];
groupshared float3 high[128];
uint ordered(float f)
{
    uint bits=asuint(f);
    return bits^((bits&0x80000000u)!=0?0xffffffffu:0x80000000u);
}
void bounds(uint i,uint lane)
{
    bool valid=i<p.n;
    float3 x=0;
    if(valid) x=state[i].xyz;
    low[lane]=valid?x:float3(3.402823466e38f);
    high[lane]=valid?x:float3(-3.402823466e38f);
    if(p.stage==7 && valid)
    {
        float3 v=state[p.n+i].xyz;
        if(state[i].w!=0) v=accelerate(v,p.dt);
        float3 dx=clampSpeed(v)*p.dt;
        float3 y=x+dx;
        if(!all(isfinite(x)) || !all(isfinite(y))) fail(64);
        low[lane]=high[lane]=y;
    }
    GroupMemoryBarrierWithGroupSync();
    for(uint width=64;width!=0; width>>=1)
    {
        if(lane<width)
        {
            low[lane]=min(low[lane],low[lane+width]);
            high[lane]=max(high[lane],high[lane+width]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if(lane==0 && valid)
    {
        precise float margin=p.stage==7?0.f:float(max(1u,p.forced))*(p.offset+asfloat(status[2]));
        float3 a=low[0]-margin,b=high[0]+margin;
        if(!all(isfinite(a)) || !all(isfinite(b))) fail(64);
        // TGS reuses the previous contact bounds between adaptive refreshes.
        // The island sweep must never replace those six persistent words.
        uint dst=p.stage==7?17+2*p.n:8;
        [unroll] for(uint j=0;j<3;++j)
        {
            InterlockedMin(status[dst+j],ordered(a[j]));
            InterlockedMax(status[dst+3+j],ordered(b[j]));
        }
    }
}
[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID,uint lane:SV_GroupIndex)
{
    uint i=tid.x+p.row*tid.y;
    if(p.stage==7) { bounds(i,lane); return; }
    if(p.stage==6)
    {
        if(i==0 && status[3]!=0)
        {
            status[8]=status[9]=status[10]=0xffffffffu;
            status[11]=status[12]=status[13]=0;
        }
        return;
    }
    if(p.stage==5)
    {
        if(status[3]!=0) bounds(i,lane);
        return;
    }
    if(i>=p.n) return;
    if(p.stage==4)
    {
        if(i!=0) return;
        float old=asfloat(status[6]);
        float wake=status[1]!=0?p.reset:max(0.f,old-p.dt);
        if(!isfinite(old) || old<0) fail(32);
        status[6]=asuint(wake);
        status[7]=uint((wake>0)!=(old>0));
        return;
    }
    float4 x=state[i],v=state[p.n+i];
    if(!all(isfinite(x)) || !all(isfinite(v)) || x.w<0) { fail(1); return; }
    if(p.stage==0) pre(i,x,v);
    else if(p.stage==1) advance(i,x,v);
    else if(p.stage==2)
    {
        if((p.flags&2)!=0 && status[3]!=0)
        {
            if(i==0) { status[4]=0; status[5]=0; }
            state[3*p.n+i]=float4(x.xyz,1);
        }
    }
    else finalize(i,x,v);
}
