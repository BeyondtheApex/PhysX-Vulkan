// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// FEMClothExternalSolve.cu, deformableCollision.cuh
#include "VolumeGeometry.slangh"
struct Push { uint n,base,capacity,edge,stage,row; float dt; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> state;
// Global vertex ids. The high bits of x and y mark invalid and colliding pairs.
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> pairs;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> delta;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
// 14 status and swept bound words, 3 indirect arguments, then
// friction and rest distance per vertex for both participating surfaces.
float2 properties(uint i) { return asfloat(uint2(status[17+2*i],status[18+2*i])); }
static const uint mark=0x80000000u;
void fail(uint bit) { InterlockedOr(status[0],bit); }
void accumulate(uint i,uint j,float v)
{
    uint old;
    InterlockedOr(delta[i][j],0,old);
    for(;;)
    {
        precise float next=asfloat(old)+v;
        if(!isfinite(next)) { fail(512); return; }
        uint seen;
        InterlockedCompareExchange(delta[i][j],old,asuint(next),seen);
        if(old==seen) break;
        old=seen;
    }
}
float2 pointTriangle(float3 x,float3 a,float3 b,float3 c)
{
    float3 ab=b-a,ac=c-a;
    float d1=inner(ab,x-a),d2=inner(ac,x-a);
    if(d1<=0 && d2<=0) return float2(0,0);
    float d3=inner(ab,x-b),d4=inner(ac,x-b);
    if(d3>=0 && d4<=d3) return float2(1,0);
    float vc=fma(d1,d4,-d3*d2);
    if(vc<=0 && d1>=0 && d3<=0) return float2(d1/(d1-d3),0);
    float d5=inner(ab,x-c),d6=inner(ac,x-c);
    if(d6>=0 && d5<=d6) return float2(0,1);
    float vb=fma(d5,d2,-d1*d6);
    if(vb<=0 && d2>=0 && d6<=0) return float2(0,d2/(d2-d6));
    float va=fma(d3,d6,-d5*d4);
    if(va<=0 && d4>=d3 && d5>=d6)
    {
        float w=(d4-d3)/((d4-d3)+(d5-d6));
        return float2(1.f-w,w);
    }
    return float2(vb,vc)*(1.f/(va+vb+vc));
}
bool lineLine(float3 a,float3 b,float3 c,float3 d,out float2 st,out float distSq)
{
    float3 r=b-a,s=d-c,x=c-a;
    float rr=sq(r),ss=sq(s);
    st=0;
    distSq=sq(x);
    if(rr<1.e-18f || ss<1.e-18f) return false;
    float lr=sqrt(rr),ls=sqrt(ss);
    float3 u=r*rsqrt(rr),v=s*rsqrt(ss);
    float cosAngle=inner(u,v);
    float det=fma(-cosAngle,cosAngle,1.f);
    if(abs(cosAngle)>.9999f || det<1.e-9f) return false;
    float g=inner(u,x)*inverseLength(lr),h=-inner(v,x)*inverseLength(ls);
    st=float2(fma(h,cosAngle,g),fma(g,cosAngle,h))*(1.f/det);
    float3 l=fma(st.x.xxx,r,a),m=fma(st.y.xxx,s,c);
    float3 path=m-l;
    distSq=fma(path.z,path.z,fma(path.y,path.y,path.x*path.x));
    return true;
}
float3 weighted(float4 w,float3 a,float3 b,float3 c,float3 d)
{
    return fma(w.w.xxx,d,fma(w.z.xxx,c,fma(w.y.xxx,b,w.x*a)));
}
void contact(uint index)
{
    uint4 ids=pairs[index];
    if(p.stage==1) pairs[index].y=ids.y&~mark;
    if((ids.x&mark)!=0 || (p.stage==2 && (ids.y&mark)==0)) return;
    ids.y&=~mark;
    if(any(ids>=p.n)) { fail(256); return; }
    float4 a=state[ids.x],b=state[ids.y],c=state[ids.z],d=state[ids.w];
    precise float4 w;
    float distSq=0;
    bool edge=p.edge!=0;
    if(edge)
    {
        float2 st;
        // Zero length and parallel pairs have s=0 and are rejected by
        // the original endpoint test. Endpoint hits belong to VT.
        if(!lineLine(a.xyz,b.xyz,c.xyz,d.xyz,st,distSq) ||
           any(st<1.e-6f) || any(st>1.f-1.e-6f)) return;
        w=float4(1.f-st.x,st.x,st.y-1.f,-st.y);
    }
    else
    {
        precise float2 st=pointTriangle(a.xyz,b.xyz,c.xyz,d.xyz);
        w=float4(1.f,-(1.f-st.x-st.y),-st.x,-st.y);
    }
    precise float3 disp=weighted(w,a.xyz,b.xyz,c.xyz,d.xyz);
    float distance2=sq(disp);
    float rest=properties(ids.x).y+properties(ids.w).y;
    if(!all(isfinite(w)) || !isfinite(distance2) || !isfinite(distSq) || !isfinite(rest))
    { fail(512); return; }
    if(p.stage==1)
    {
        if(distance2>rest*rest) return;
        pairs[index].y=ids.y|mark;
        [unroll] for(uint j=0;j<4;++j)
            if(abs(w[j])>1.e-3f) accumulate(ids[j],3,abs(w[j]));
        return;
    }
    precise float3 normal;
    if(!edge) distSq=distance2;
    if(distSq<1.e-10f)
    {
        normal=edge?wedge(b.xyz-a.xyz,d.xyz-c.xyz):wedge(c.xyz-b.xyz,d.xyz-b.xyz);
        float m=sq(normal);
        if(!edge && m<1.e-14f) return;
        normal*=rsqrt(m);
        if(!edge && inner(normal,a.xyz-b.xyz)<0) normal=-normal;
    }
    else normal=disp*rsqrt(distSq);
    float4 counts=asfloat(uint4(delta[ids.x].w,delta[ids.y].w,delta[ids.z].w,delta[ids.w].w));
    precise float4 weights=counts*float4(a.w,b.w,c.w,d.w)*w;
    // CUDA rounds the second edge weight's product before the first.
    // A vertex-triangle pair has unit first weight and uses the opposite order.
    precise float first=edge?fma(weights.x,w.x,weights.y*w.y):fma(weights.y,w.y,weights.x*w.x);
    precise float denom=fma(weights.w,w.w,fma(weights.z,w.z,first));
    if(denom<1.e-14f) return;
    float inv=1.f/denom;
    precise float lambda=(rest-inner(disp,normal))*inv;
    float3 push=lambda*normal;
    float mu=.25f*(properties(ids.x).x+properties(ids.y).x+properties(ids.z).x+properties(ids.w).x);
    uint prev=3*p.n;
    float3 relative=weighted(w,a.xyz-state[prev+ids.x].xyz,b.xyz-state[prev+ids.y].xyz,
                               c.xyz-state[prev+ids.z].xyz,d.xyz-state[prev+ids.w].xyz);
    if(edge)
    {
        float3 initial=fma(w.x.xxx,a.xyz-state[prev+ids.x].xyz,w.y*(b.xyz-state[prev+ids.y].xyz));
        relative=fma(w.w.xxx,d.xyz-state[prev+ids.w].xyz,fma(w.z.xxx,c.xyz-state[prev+ids.z].xyz,initial));
    }
    float3 tangent=fma(-inner(relative,normal).xxx,normal,relative);
    float mag=sq(tangent);
    if(mu!=0 && mag>1.e-14f)
    {
        tangent*=rsqrt(mag);
        float slide=min(max(0.f,inner(relative,tangent)*inv),mu*abs(lambda));
        push=fma(-slide.xxx,tangent,push);
    }
    if(!all(isfinite(push)) || !isfinite(mu) || !isfinite(denom)) { fail(512); return; }
    [unroll] for(uint k=0;k<4;++k)
        if(counts[k]>0) for(uint j=0;j<3;++j) accumulate(ids[k],j,weights[k]*push[j]);
}
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint count=status[4+p.edge];
    if(p.stage==0)
    {
        if(id.x!=0) return;
        if(count>p.capacity) { fail(128); count=0; }
        uint groups=(count+127)/128,rows=max(1u,(groups+65534)/65535);
        status[14]=(groups+rows-1)/rows;
        status[15]=rows;
        status[16]=1;
        return;
    }
    if(p.stage<3)
    {
        uint index=id.x+128*status[14]*id.y;
        if(index<count && count<=p.capacity) contact(p.base+index);
        return;
    }
    uint i=id.x+p.row*id.y;
    if(i>=p.n) return;
    float4 value=asfloat(delta[i]);
    if(value.w!=0)
    {
        float3 dx=value.xyz*(1.f/value.w);
        float3 pos=state[i].xyz+dx;
        float3 vel=fma(dx,(1.f/p.dt).xxx,state[p.n+i].xyz);
        float3 accumulated=state[2*p.n+i].xyz+dx;
        if(!all(isfinite(pos)) || !all(isfinite(vel)) || !all(isfinite(accumulated))) { fail(512); return; }
        state[i].xyz=pos;
        state[p.n+i].xyz=vel;
        state[2*p.n+i].xyz=accumulated;
    }
    delta[i]=0;
}
