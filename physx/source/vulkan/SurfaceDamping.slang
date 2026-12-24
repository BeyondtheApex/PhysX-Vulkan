// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// FEMCloth.cu in-plane and bending damping. Both passes use the unmodified
// velocities. Only the final pass applies their sum and clears the workspace.
#include "VolumeGeometry.slangh"
struct Push { uint n,tris,pairs,stage,row; float dt; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> state;
[[vk::binding(1,0)]] StructuredBuffer<uint4> model;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> delta;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
void fail() { InterlockedOr(status[0],64); }
void addDelta(uint i,float3 value)
{
    [unroll] for(uint j=0;j<3;++j)
    {
        uint old;
        InterlockedOr(delta[i][j],0,old);
        for(;;)
        {
            float next=asfloat(old)+value[j];
            if(!isfinite(next)) { fail(); return; }
            uint seen;
            InterlockedCompareExchange(delta[i][j],old,asuint(next),seen);
            if(old==seen) break;
            old=seen;
        }
    }
}
float normalize3(inout float3 v)
{
    float m=sqrt(sq(v));
    if(m>0) v*=inverseLength(m);
    return m;
}
float3 velocity(uint i) { return state[p.n+i].xyz; }
float3 project(float3 v,float3 n)
{
    float u=inner(n,v)/sq(n);
    return fma(-u.xxx,n,v);
}
float3 relative(float3 v,float3 sum)
{
    return fma(float3(-1.f/3.f),sum,v);
}
// The angular projection rounds X before the Y and Z multiply-adds.
// The geometric dot product rounds Y first.
float angular(float3 axis,float3 v)
{
    return fma(axis.z,v.z,fma(axis.y,v.y,axis.x*v.x));
}
void plane(uint3 ids,float damping)
{
    if(any(ids>=p.n) || !isfinite(damping) || damping<0) { fail(); return; }
    float factor=min(damping*p.dt,1.f);
    if(factor==0) return;
    float4 a=state[ids.x],b=state[ids.y],c=state[ids.z];
    float mass=a.w+b.w+c.w;
    if(mass==0) return;
    float3 normal=wedge(b.xyz-a.xyz,c.xyz-a.xyz);
    if(normalize3(normal)<1.e-6f) return;
    float3 va=velocity(ids.x),vb=velocity(ids.y),vc=velocity(ids.z);
    float3 center=a.xyz+b.xyz+c.xyz;
    float3 average=va+vb+vc;
    va=project(relative(va,average),normal);
    vb=project(relative(vb,average),normal);
    vc=project(relative(vc,average),normal);
    float3 da=wedge(normal,relative(a.xyz,center));
    float3 db=wedge(normal,relative(b.xyz,center));
    float3 dc=wedge(normal,relative(c.xyz,center));
    float la=normalize3(da),lb=normalize3(db),lc=normalize3(dc);
    if(min(la,min(lb,lc))<=0) { fail(); return; }
    precise float rot=angular(db,vb)*inverseLength(lb);
    rot=fma(angular(da,va),inverseLength(la),rot);
    rot=fma(angular(dc,vc),inverseLength(lc),rot)*(1.f/3.f);
    float3 u=fma((rot*la).xxx,da,-va);
    float3 v=fma((rot*lb).xxx,db,-vb);
    float3 w=fma((rot*lc).xxx,dc,-vc);
    float3 shift=u+v+w;
    float inv=1.f/mass;
    if(a.w!=0) addDelta(ids.x,relative(u,shift)*(a.w*inv*factor));
    if(b.w!=0) addDelta(ids.y,relative(v,shift)*(b.w*inv*factor));
    if(c.w!=0) addDelta(ids.z,relative(w,shift)*(c.w*inv*factor));
}
void bending(uint4 ids,float stiffness,float damping)
{
    if(any(ids>=p.n) || !isfinite(stiffness) || !isfinite(damping) || damping<0) { fail(); return; }
    float factor=min(damping*p.dt,1.f);
    if(factor==0 || stiffness==0) return;
    float4 a=state[ids.z],b=state[ids.w],x=state[ids.x],y=state[ids.y];
    float mass=a.w+b.w+x.w+y.w;
    if(mass==0) return;
    float3 edge=b.xyz-a.xyz;
    if(normalize3(edge)<1.e-6f) return;
    float3 u=wedge(edge,x.xyz-a.xyz),v=wedge(edge,y.xyz-a.xyz);
    float lu=normalize3(u),lv=normalize3(v);
    if(min(lu,lv)<=0) { fail(); return; }
    float3 linear=.5f*(velocity(ids.z)+velocity(ids.w));
    precise float first=inner(u,velocity(ids.x)-linear)*inverseLength(lu);
    float rotation=fma(angular(v,velocity(ids.y)-linear),inverseLength(lv),-first)*factor;
    float xScale=rotation*lu,yScale=-rotation*lv;
    precise float3 shift=fma(yScale.xxx,v,xScale*u)*.25f;
    float3 dx=fma(xScale.xxx,u,-shift),dy=fma(yScale.xxx,v,-shift);
    float inv=1.f/mass;
    if(a.w!=0) addDelta(ids.z,-shift*(a.w*inv));
    if(b.w!=0) addDelta(ids.w,-shift*(b.w*inv));
    if(x.w!=0) addDelta(ids.x,dx*(x.w*inv));
    if(y.w!=0) addDelta(ids.y,dy*(y.w*inv));
}
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+p.row*id.y;
    if(p.stage==2)
    {
        if(i>=p.n) return;
        float4 v=state[p.n+i];
        v.xyz+=asfloat(delta[i].xyz);
        if(!all(isfinite(v))) { fail(); return; }
        state[p.n+i]=v;
        delta[i]=0;
        return;
    }
    if(i>=(p.stage==0?p.tris:p.pairs)) return;
    uint index=p.stage==0?i:i+p.tris;
    float4 param=asfloat(model[p.tris+p.pairs+index]);
    if(p.stage==0) plane(model[index].xyz,param.x);
    else bending(model[index],param.y,param.z);
}
