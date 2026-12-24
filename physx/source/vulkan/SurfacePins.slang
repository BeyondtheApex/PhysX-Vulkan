// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// FEMClothExternalSolve.cu, cloth_rigidAttachmentPrepareLaunch and attachments.cuh
#include "VolumeGeometry.slangh"
struct Push
{
    uint n,count,row,stage;
    float dt,bias;
    uint tgs,refs;
    uint first,planes,slots;
    float pen;
    uint tris,roundShapes;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> state;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> pins;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> delta;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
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

float3 point(float3 x,float3 y,float3 z,float3 weights)
{
    return fma(z,weights.z.xxx,fma(x,weights.x.xxx,y*weights.y));
}
// The contact preparation dot product rounds x first, unlike the contact solve.
float mass(float3 a,float3 b)
{
    return fma(a.z,b.z,fma(a.y,b.y,a.x*b.x));
}
void pin(uint i)
{
    uint base=p.first+4*i;
    uint3 ids=pins[base].xyz;
    if(any(ids>=p.n)) { fail(4096); return; }
    float3 w=asfloat(pins[base+1].xyz);
    uint at=p.stage==0?0:(p.tgs!=0?2*p.n:p.n);
    float4 a=state[at+ids.x],b=state[at+ids.y],c=state[at+ids.z];
    float3 inv=float3(a.w,b.w,c.w);
    if(p.stage==1)
    {
        [unroll] for(uint j=0;j<3;++j)
            if(w[j]>1.e-3f && inv[j]!=0) accumulate(ids[j],3,1.f);
        return;
    }
    precise float3 x=point(a.xyz,b.xyz,c.xyz,w);
    precise float3 q=w*w;
    float m=mass(q,inv);
    if(p.stage==0)
    {
        float3 target=asfloat(pins[base+2].xyz);
        pins[base+3]=asuint(float4(target-x,m>0?1.f/m:0));
        return;
    }
    float4 data=asfloat(pins[base+3]);
    float3 split=inv*asfloat(uint3(delta[ids.x].w,delta[ids.y].w,delta[ids.z].w));
    float weighted=mass(q,split);
    if(data.w==0 || weighted==0) return;
    float refs=float(p.refs);
    precise float den=refs/data.w-fma(refs,m,-weighted);
    float rate=1.f/p.dt;
    precise float3 error=p.tgs!=0?fma(-data.xyz,p.bias.xxx,x)*rate:fma(-data.xyz*p.bias,rate.xxx,x);
    precise float3 shift=-p.dt*(error*(1.f/den));
    if(!all(isfinite(shift))) { fail(4096); return; }
    [unroll] for(uint j=0;j<3;++j)
    {
        float factor=split[j]*w[j];
        if(factor>0)
            for(uint k=0;k<3;++k) accumulate(ids[j],k,shift[k]*factor);
    }
}
float friction(float a,float b,uint mode)
{
    if(mode==1) return min(a,b);
    if(mode==2) return a*b;
    if(mode==3) return max(a,b);
    return .5f*(a+b);
}
float3 tangentAxis(float3 n)
{
    float3 right=float3(1,0,0);
    if(abs(n.y)<=.9999f)
    {
        right=float3(n.z,0,-n.x);
        right*=inverseLength(sqrt(sq(right)));
    }
    return right;
}
uint shapeBase() { return p.first+4*p.count; }
uint triBase() { return 1+(p.n+3)/4; }
bool filtered(uint i)
{
    const uint word=pins[triBase()+p.tris+i/128][(i/32)%4];
    return (word&(1u<<(i%32)))!=0;
}
uint slotBase() { return shapeBase()+4*(p.planes+p.roundShapes); }
uint rowIndex(uint i) { return slotBase()+i*(p.roundShapes!=0?3:2); }
void writeRow(uint j,float3 normal,float pen,float mu,float3 weights)
{
    if(!isfinite(pen) || !isfinite(mu) || !all(isfinite(normal)) || !all(isfinite(weights))) { fail(8192); return; }
    uint ticket;
    InterlockedAdd(pins[0].x,1,ticket);
    if(ticket>=p.slots) { fail(0x4000u); return; }
    uint outAt=rowIndex(ticket);
    pins[outAt]=uint4(j,0,asuint(mu),0);
    pins[outAt+1]=asuint(float4(normal,pen));
    if(p.roundShapes!=0) pins[outAt+2]=asuint(float4(weights,0));
}
float3 closest(float3 x,float3 a,float3 b,float3 c,out float2 st)
{
    float3 ab=b-a,ac=c-a;
    float d1=inner(ab,x-a),d2=inner(ac,x-a);
    st=0;
    if(d1<=0 && d2<=0) return a;
    float d3=inner(ab,x-b),d4=inner(ac,x-b);
    if(d3>=0 && d4<=d3) { st.x=1; return b; }
    float vc=fma(d1,d4,-d3*d2);
    if(vc<=0 && d1>=0 && d3<=0)
    {
        st.x=d1*(1.f/(d1-d3));
        return fma(ab,st.xxx,a);
    }
    float d5=inner(ab,x-c),d6=inner(ac,x-c);
    if(d6>=0 && d5<=d6) { st.y=1; return c; }
    float vb=fma(d5,d2,-d1*d6);
    if(vb<=0 && d2>=0 && d6<=0)
    {
        st.y=d2*(1.f/(d2-d6));
        return fma(ac,st.yyy,a);
    }
    float va=fma(d3,d6,-d5*d4);
    if(va<=0 && d4>=d3 && d5>=d6)
    {
        st.y=(d4-d3)*(1.f/((d4-d3)+(d5-d6)));
        st.x=1-st.y;
        return fma(c-b,st.yyy,b);
    }
    st=float2(vb,vc)*(1.f/(va+vb+vc));
    return fma(ac,st.yyy,fma(ab,st.xxx,a));
}
float3 movement(uint3 ids,float3 w)
{
    return point(state[2*p.n+ids.x].xyz,state[2*p.n+ids.y].xyz,state[2*p.n+ids.z].xyz,w);
}
// Segment-triangle candidates follow capsuleTriangle.cuh. Equal distances
// choose the second end or the last edge to preserve the contact location.
float3 edgeDistance(float3 p0,float3 u,float3 a,float3 b)
{
    float3 r=p0-a;
    float aa=sq(u),bb=sq(b),ab=inner(u,b),ar=inner(u,r),br=inner(b,r);
    float den=fma(aa,bb,-ab*ab);
    float s=den<1.e-6f?.5f:saturate(fma(ab,br,-ar*bb)*(1.f/den));
    float t=bb>1.e-6f?saturate(fma(ab,s,br)*(1.f/bb)):0;
    s=aa>1.e-6f?saturate(fma(ab,t,-ar)*(1.f/aa)):0;
    precise float3 first=fma(u,s.xxx,p0);
    precise float3 last=fma(b,t.xxx,a);
    return float3(sq(first-last),s,t);
}
bool inside(float2 st)
{
    return all(st>=-1.e-6f) && all(st<=1.000001f) && st.x+st.y<=1.000001f;
}
float2 bary(float3 r,float3 ab,float3 ac,float4 g)
{
    float d=inner(r,ab),e=inner(r,ac);
    return float2(fma(g.z,d,-g.y*e),fma(g.x,e,-g.y*d))*g.w;
}
float3 unitOrZero(float3 v)
{
    float m=sq(v);
    return m>0?v*rsqrt(m):float3(0);
}
float4 capsuleCandidate(float3 start,float3 end,float3 a,float3 b,float3 c)
{
    float3 ab=b-a,ac=c-a,v=end-start;
    float4 g=float4(sq(ab),inner(ab,ac),sq(ac),0);
    float det=fma(g.x,g.z,-g.y*g.y);
    g.w=det>0?1.f/det:3.402823466e38f;
    float3 n=unitOrZero(wedge(ab,ac));
    float h=inner(n,start-a),k=inner(n,end-a),den=inner(n,v);
    if(h*k<=0 && den!=0)
    {
        float t=-h*(1.f/den);
        float2 st=bary(fma(v,t.xxx,start)-a,ab,ac,g);
        if(inside(st)) return float4(0,t,st);
    }
    float2 p0=bary(fma(n,(-h).xxx,start)-a,ab,ac,g);
    float2 p1=bary(fma(n,(-k).xxx,end)-a,ab,ac,g);
    float4 x=float4(h*h,0,p0),y=float4(k*k,1,p1);
    if(inside(p0) && inside(p1)) return x.x<y.x?x:y;
    float3 r=edgeDistance(start,v,a,ab);
    float3 s=edgeDistance(start,v,b,c-b);
    float3 t=edgeDistance(start,v,a,ac);
    float4 hit=float4(t.xy,0,t.z);
    if(s.x<t.x) hit=float4(s.xy,1-s.z,s.z);
    if(r.x<hit.x) hit=float4(r,0);
    if(inside(p0) && x.x<hit.x) return x;
    if(inside(p1) && y.x<hit.x) return y;
    return hit;
}
float3 axis(float4 q)
{
    return float3(fma(q.x,2*q.x,fma(q.w,2*q.w,-1.f)),fma(q.z,2*q.w,2*q.y*q.x),fma(-q.y,2*q.w,2*q.z*q.x));
}
void roundContact(uint i)
{
    if(p.roundShapes==0 || i>=p.tris*p.roundShapes) return;
    uint j=i%p.tris,k=i/p.tris;
    uint at=shapeBase()+4*(p.planes+k);
    float4 center=asfloat(pins[at]),mat=asfloat(pins[at+2]);
    uint4 face=pins[triBase()+j];
    if(any(face.xyz>=p.n)) { fail(8192); return; }
    if(filtered(face.x) && filtered(face.y) && filtered(face.z)) return;
    float3 a=state[face.x].xyz,b=state[face.y].xyz,c=state[face.z].xyz;
    float height=asfloat(pins[at+3].x);
    if(height>0)
    {
        float3 direction=axis(asfloat(pins[at+1]));
        float3 start=fma(direction,height.xxx,center.xyz);
        float3 end=fma(-direction,height.xxx,center.xyz);
        float4 hit=capsuleCandidate(start,end,a,b,c);
        if(!all(isfinite(hit))) { fail(8192); return; }
        float reach=mat.w+center.w;
        if(hit.x>=reach*reach) return;
        precise float3 w=float3(1.f-hit.z-hit.w,hit.zw);
        // The capsule witness rounds the first vertex product, unlike the
        // y-first interpolation of motion used by the constraint solver.
        precise float3 witness=fma(c,w.zzz,fma(b,w.yyy,a*w.x));
        float3 n=unitOrZero(fma(end-start,hit.yyy,start)-witness);
        float mu=friction(mat.x,asfloat(face.w),asuint(mat.y));
        precise float pen=((sqrt(hit.x)-mat.w)-mat.z)+mass(movement(face.xyz,w),n);
        writeRow(0x80000000u|j,n,pen,mu,w);
        return;
    }
    precise float2 st;
    precise float3 v=closest(center.xyz,a,b,c,st)-center.xyz;
    float bound=mat.w+center.w;
    precise float d2=sq(v);
    if(!isfinite(d2)) { fail(8192); return; }
    if(d2>=bound*bound) return;
    // Round the distance before the reciprocal, also when the contact lies on an edge.
    precise float d=sqrt(d2);
    float3 n;
    if(d>1.e-8f) n=-v*inverseLength(d);
    else
    {
        float3 crossN=wedge(b-a,c-a);
        n=-crossN*inverseLength(sqrt(sq(crossN)));
    }
    precise float3 w=float3(1.f-st.x-st.y,st);
    float mu=friction(mat.x,asfloat(face.w),asuint(mat.y));
    precise float pen=((d-mat.w)-mat.z)+mass(movement(face.xyz,w),n);
    writeRow(0x80000000u|j,n,pen,mu,w);
}
// Each plane tests the current predicted position of every vertex.
// Compact contacts before the indirect count and solve dispatches.
void generate(uint i)
{
    uint vertices=p.n*p.planes;
    if(i>=vertices) { roundContact(i-vertices); return; }
    uint j=i%p.n,k=i/p.n;
    if(k>=p.planes || filtered(j)) return;
    uint at=shapeBase()+4*k;
    float4 origin=asfloat(pins[at]),q=asfloat(pins[at+1]);
    float4 mat=asfloat(pins[at+2]);
    precise float3 v=(state[j].xyz-origin.xyz)*2.f;
    precise float w2=fma(q.w,q.w,-.5f);
    precise float first=fma(v.x,w2,-wedge(q.xyz,v).x*q.w);
    precise float dist=fma(q.x,inner(q.xyz,v),first);
    if(!isfinite(dist)) { fail(8192); return; }
    if(dist>origin.w) return;
    float3 normal=-axis(q);
    float mu=friction(mat.x,asfloat(pins[1+j/4][j%4]),asuint(mat.y));
    float pen=(dist-mat.z)+mass(state[2*p.n+j].xyz,normal);
    writeRow(j,normal,pen,mu,float3(1,0,0));
}
void solve(uint i)
{
    if(i>=p.slots || i>=pins[0].x) return;
    uint at=rowIndex(i);
    uint4 item=pins[at];
    bool isFace=(item.x&0x80000000u)!=0;
    uint id=item.x&0x7fffffffu;
    if(id>=(isFace?p.tris:p.n)) { fail(8192); return; }
    uint3 ids=id.xxx;
    float3 w=float3(1,0,0);
    if(isFace)
    {
        ids=pins[triBase()+id].xyz;
        w=asfloat(pins[at+2].xyz);
    }
    float4 n=asfloat(pins[at+1]);
    float3 rel=-movement(ids,w);
    float3 inv=float3(state[2*p.n+ids.x].w,state[2*p.n+ids.y].w,state[2*p.n+ids.z].w);
    float invDt=1.f/p.dt;
    float cn=max(p.pen,(n.w+inner(rel,n.xyz))*invDt);
    if(!isfinite(cn)) { fail(8192); return; }
    if(p.stage==6)
    {
        if(item.y==0 && cn>=0) return;
        pins[at].y=1;
        [unroll] for(uint k=0;k<3;++k)
            if(inv[k]!=0 && w[k]>1.e-3f) accumulate(ids[k],3,1.f);
        return;
    }
    if(item.y==0) return;
    float3 masses=inv*asfloat(uint3(delta[ids.x].w,delta[ids.y].w,delta[ids.z].w));
    float unit=inner(w*w,masses);
    float mult=unit>0?1.f/unit:0;
    float old=asfloat(item.w);
    float dn=max(-cn*mult,-old);
    float3 right=tangentAxis(n.xyz),up=wedge(n.xyz,right);
    float2 ct=float2(inner(right,rel),inner(up,rel))*invDt;
    precise float3 tangentVel=fma(right,ct.xxx,up*ct.y);
    float len2=sq(tangentVel);
    float3 tangent=0;
    float df=0;
    if(len2>1.e-14f)
    {
        tangent=tangentVel*rsqrt(len2);
        float2 lt=ct*mult;
        df=-min(sqrt(fma(lt.x,lt.x,lt.y*lt.y)),asfloat(item.z)*abs(dn));
    }
    precise float3 shift=-fma(n.xyz,dn.xxx,tangent*df)*p.dt;
    if(!isfinite(old+dn) || !isfinite(unit) || !all(isfinite(shift))) { fail(8192); return; }
    pins[at].w=asuint(old+dn);
    [unroll] for(uint k=0;k<3;++k)
    {
        float factor=w[k]*masses[k];
        if(factor!=0) for(uint j=0;j<3;++j) accumulate(ids[k],j,shift[j]*factor);
    }
}
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+p.row*id.y;
    if(i<id.x) return;
    if(p.stage==4) { generate(i); return; }
    if(p.stage==5)
    {
        if(i==0)
        {
            uint groups=(min(pins[0].x,p.slots)+127)/128;
            pins[0].yzw=uint3(min(groups,65535u),(groups+65534)/65535,1);
        }
        return;
    }
    if(p.stage>=6) { solve(i); return; }
    if(p.stage<3)
    {
        if(i<p.count) pin(i);
        return;
    }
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
