// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "VolumeGeometry.slangh"
#define PX_SHELL_PAIR
#include "SurfaceMembrane.slangh"
#ifdef PX_SHELL_LOCAL
struct Push { uint n,pairs,copies,flags,start,count,row,stage; float dt; uint w0,w1,w2; };
#else
struct Push { uint n,pairs,copies,flags,start,count,row,stage; float dt; };
#endif
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> state;
[[vk::binding(1,0)]] StructuredBuffer<uint> model;
#ifdef PX_SHELL_LOCAL
// Positions travel between invocations within the same dispatch.
[[vk::binding(2,0)]] globallycoherent RWStructuredBuffer<float4> work;
#else
[[vk::binding(2,0)]] RWStructuredBuffer<float4> work;
#endif
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
void fail() { InterlockedOr(status[0],256); }
uint4 vectorAt(uint i)
{
    uint base=4*i;
    return uint4(model[base],model[base+1],model[base+2],model[base+3]);
}
uint endAt(uint i) { return model[28*p.pairs+i]; }
uint startAt(uint i) { return i==0?0:endAt(i-1); }
// Odd rational approximation to atan on [0,1]. Use explicit FP32
// range reduction to preserve quadrant and signed zero handling.
float hingeAngle(float y,float x)
{
    float a=abs(x),b=abs(y);
    if(max(a,b)==0) return 0;
    float u=min(a,b)*(1.f/max(a,b));
    float t=u*u;
    float num=fma(t,fma(-.8233629465103149f,t,-5.674867153167725f),-6.565555095672607f);
    float den=fma(t,fma(t,t+11.33538818359375f,28.84246826171875f),19.69667053222656f);
    float angle=fma(u*(t*num),1.f/den,u);
    if(b>a) angle=1.57079632679f-angle;
    if(x<0) angle=3.14159265359f-angle;
    return asfloat(asuint(angle)|(asuint(y)&0x80000000u));
}
void bend(inout float3 a,inout float3 b,inout float3 c,inout float3 d,float4 mass,
          float2 rest,inout float lambda)
{
    if(rest.y<=0) return;
    float3 axis=d-c;
    float length=sqrt(fma(axis.z,axis.z,fma(axis.y,axis.y,axis.x*axis.x)));
    if(length<eps) return;
    axis*=1.f/max(length,eps);
    float3 u=wedge(c-a,d-a),v=wedge(d-b,c-b);
    float m=sq(u),n=sq(v);
    if(m<=0 || n<=0) { fail(); return; }
    float r=rsqrt(m),s=rsqrt(n);
    u*=r; v*=s;
    float angle=hingeAngle(inner(wedge(u,v),axis),inner(u,v));
    float constraint=angle-rest.x;
    if(abs(constraint+6.28318530718f)<abs(constraint)) constraint+=6.28318530718f;
    else if(abs(constraint-6.28318530718f)<abs(constraint)) constraint-=6.28318530718f;
    constraint=clamp(constraint,-1.57079632679f,1.57079632679f);
    u*=r; v*=s;
    float3 g0=-length*u,g1=-length*v;
    float3 g2=fma(inner(d-a,axis).xxx,u,inner(d-b,axis)*v);
    float3 g3=fma(inner(c-a,axis).xxx,u,inner(c-b,axis)*v);
    float inv=1.f/p.dt;
    float alpha=rest.y*inv*inv;
    float denom=fma(mass.w,sq(g3),fma(mass.z,sq(g2),fma(mass.x,sq(g0),mass.y*sq(g1))))+alpha;
    if(denom<eps) return;
    precise float dl=fma(-lambda,alpha,-constraint)*(1.f/denom);
    lambda+=dl;
    a=fma((dl*mass.x).xxx,g0,a);
    b=fma((dl*mass.y).xxx,g1,b);
    c=fma((dl*mass.z).xxx,g2,c);
    d=fma((-dl*mass.w).xxx,g3,d);
}

void pairSolve(uint i)
{
    uint4 ids=vectorAt(i),dest=vectorAt(p.pairs+i);
    uint base=4*p.pairs+p.copies;
    if(any(ids>=p.n) || any(dest>=base)) { fail(); return; }
    uint4 parameters=vectorAt(2*p.pairs+i),lengths=vectorAt(4*p.pairs+i);
    uint4 routes=uint4(parameters.w,lengths.yzw);
    uint4 copies=routes&0x7fffffffu;
    if(any(copies==0) || any(copies>p.copies)) { fail(); return; }
    float4 pos[4];
    float4 mass;
    [unroll] for(uint j=0;j<4;++j)
    {
        // Forwarded slots are overwritten by one earlier partition each
        // iteration. Preserve the state lookup for pinned predecessors.
        float4 entry=0;
        if((routes[j]&0x80000000u)!=0) entry=work[i+p.pairs*j];
        if(entry.w==0) entry=state[ids[j]];
        mass[j]=float(copies[j])*entry.w;
        pos[j]=entry;
    }
    bool tgs=(p.flags&1)!=0;
    float4 lambda=0;
    float hinge=0;
    if(!tgs)
    {
        lambda=work[base+i];
        hinge=work[base+p.pairs+i].x;
    }
    if((p.flags&2)!=0)
    {
        float4 edges=asfloat(vectorAt(3*p.pairs+i));
        float sharedLength=asfloat(lengths.x);
        float2 det=sharedLength*edges.yw;
        if(abs(det.x)>eps)
        {
            float4 q=float4(edges.y,0,-edges.x,sharedLength)*(1.f/det.x);
            membrane(pos[2].xyz,pos[3].xyz,pos[0].xyz,mass.zwx,q,asfloat(vectorAt(5*p.pairs+i).xyz),p.dt,lambda.xy);
        }
        if(abs(det.y)>eps)
        {
            float4 q=float4(edges.w,0,-edges.z,sharedLength)*(1.f/det.y);
            membrane(pos[2].xyz,pos[3].xyz,pos[1].xyz,mass.zwy,q,asfloat(vectorAt(6*p.pairs+i).xyz),p.dt,lambda.zw);
        }
    }
    bend(pos[0].xyz,pos[1].xyz,pos[2].xyz,pos[3].xyz,mass,asfloat(parameters.xy),hinge);
    if(!all(isfinite(lambda)) || !isfinite(hinge)) { fail(); return; }
    if(!tgs)
    {
        work[base+i]=lambda;
        work[base+p.pairs+i]=float4(hinge,0,0,0);
    }
    [unroll] for(uint j=0;j<4;++j)
    {
        if(!all(isfinite(pos[j]))) { fail(); return; }
        work[dest[j]]=pos[j];
    }
}
void reduceVertex(uint i)
{
    float4 x=state[i];
    if(x.w==0) return;
    uint start=startAt(i),end=endAt(i);
    if(end>p.copies || end<start) { fail(); return; }
    if(start==end) return;
    float3 sum=0;
    for(uint j=start;j<end;++j)
    {
        uint k=4*p.pairs+j;
        sum+=work[k].xyz-x.xyz;
    }
    precise float3 dx=sum*(1.f/float(end-start));
    float4 v=state[p.n+i],d=state[2*p.n+i];
    x.xyz+=dx;
    d.xyz+=dx;
    v.xyz=fma(dx,(1.f/p.dt).xxx,v.xyz);
    if(!all(isfinite(x)) || !all(isfinite(v)) || !all(isfinite(d))) { fail(); return; }
    state[i]=x;
    state[p.n+i]=v;
    state[2*p.n+i]=d;
}
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
#ifdef PX_SHELL_LOCAL
    uint i=id.x,first=0;
    for(uint part=0;part<p.count;++part)
    {
        uint packed=part<4?p.w0:(part<8?p.w1:p.w2);
        uint width=(packed>>(8*(part&3)))&255;
        if(i<width) pairSolve(first+i);
        // All 128 lanes, even those without a pair, must synchronize
        // before a later partition or the vertex reduction reads work.
        DeviceMemoryBarrierWithGroupSync();
        first+=width;
    }
    for(uint v=i;v<p.n;v+=128) reduceVertex(v);
#else
    uint i=id.x+p.row*id.y;
    if(i>=p.count) return;
    if(p.stage==0) pairSolve(i+p.start);
    else reduceVertex(i);
#endif
}
