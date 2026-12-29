// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// FEMClothExternalSolve.cu, cloth_rigidAttachmentPrepareLaunch and attachments.cuh
#include "SurfaceRows.slangh"
#ifdef PX_SURFACE_DYNAMIC
#include "VolumeImpulse.slangh"
bool lookupRigid(uint driver,out uint body,out uint sums,out uint link)
{
    body=sums=0;
    link=0xffffffffu;
    uint key=pins[driver].w;
    if((key&0x80000000u)==0) return true;
    uint node=key&0x7fffffffu;
    uint slot;
    if(!volumeSlot(p.nodes,p.bodies,node,pins[driver+2].x,slot,link)) { fail(8192); return false; }
    body=p.nodes+8*slot;
    sums=p.nodes+8*p.bodies+2*slot;
    return true;
}
void updateDirectPrimitive(uint i)
{
    uint rounds=p.faceShapes-p.boxes-p.hulls-p.terrain-p.cores;
    if(i>=rounds+p.boxes) return;
    uint at=i<rounds?shapeBase()+4*(p.planes+i):boxBase(i-rounds);
    uint key=pins[at+2].y>>2;
    if(key==0) return;
    if(key>p.drivers) { fail(8192); return; }
    uint base=motionBase()+5*(key-1);
    uint node=pins[base].w;
    if((node&0x80000000u)==0 || pins[base+2].x!=0) return;
    uint body,sums,link;
    if(!lookupRigid(base,body,sums,link)) return;
    // ParticleIsland keeps the mass-frame orientation in four padding lanes.
    float4 q=asfloat(uint4(rigidTable[body+1].w,rigidTable[body+2].w,
                           rigidTable[body+3].w,rigidTable[node&0x7fffffffu].w));
    float4 local=asfloat(pins[at+1]);
    float3 center=asfloat(rigidTable[body].xyz)+boxRotate(q,asfloat(pins[at].xyz));
    float4 world=float4(local.xyz*q.w+q.xyz*local.w+wedge(q.xyz,local.xyz),q.w*local.w-inner(q.xyz,local.xyz));
    if(!all(isfinite(center)) || !all(isfinite(world))) { fail(8192); return; }
    pins[at].xyz=asuint(center);
    pins[at+1]=asuint(world);
}
#endif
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

void pin(uint i)
{
    uint base=p.first+4*i;
    uint3 ids=pins[base].xyz;
    if(any(ids>=p.n)) { fail(4096); return; }
    float3 w=asfloat(pins[base+1].xyz);
    uint at=p.stage==0?0:(p.tgs!=0?2*p.n:p.n);
    float4 a=state[at+ids.x],b=state[at+ids.y],c=state[at+ids.z];
    float3 inv=float3(a.w,b.w,c.w);
    uint key=pins[base].w;
    if(key>p.drivers) { fail(4096); return; }
    uint driver=key!=0?motionBase()+5*(key-1):0;
    uint body=0;
#ifdef PX_SURFACE_DYNAMIC
    uint sums=0,link=0xffffffffu;
    if(driver!=0 && !lookupRigid(driver,body,sums,link)) return;
#endif
    if(p.stage==1)
    {
#ifdef PX_SURFACE_DYNAMIC
        // Count attachments across all surfaces independently of contacts.
        if(body!=0) InterlockedAdd(rigidTable[sums+1].w,1);
#endif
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
        if(driver!=0)
        {
            // Rotate the mass-frame point once. Reuse the world-space
            // lever arm for all PGS/TGS iterations of this frame.
            float4 r=asfloat(pins[base+3]);
            float3 v=2.f*target;
            precise float3 term=wedge(r.xyz,v)*r.w;
            precise float3 sum=fma(v,fma(r.w,r.w,-.5f).xxx,term);
            // Preparation runs in the static pass before the island
            // lookup. A nonzero point.w identifies the link rotation
            // order in cloth_rigidAttachmentPrepareLaunch.
            if(pins[base+2].w!=0)
            {
                precise float3 axial=v*fma(r.w,r.w,-.5f);
                sum=fma(wedge(r.xyz,v),r.w.xxx,axial);
            }
            float3 arm=fma(r.xyz,inner(r.xyz,v).xxx,sum);
            pins[base+2].xyz=asuint(arm);
            target=arm+asfloat(pins[driver].xyz);
        }
        pins[base+3]=asuint(float4(target-x,m>0?1.f/m:0));
        return;
    }
    float4 data=asfloat(pins[base+3]);
    float3 split=inv*asfloat(uint3(delta[ids.x].w,delta[ids.y].w,delta[ids.z].w));
    float weighted=mass(q,split);
    if(body==0 && (data.w==0 || weighted==0)) return;
    float refs=float(driver!=0?pins[driver+2].w:p.refs);
    float3 inverse=data.www;
    float rate=1.f/p.dt;
    float3 speed=0;
    float3 rx=0,ry=0,rz=0;
#ifdef PX_SURFACE_DYNAMIC
    float invMass=0;
#endif
    if(driver!=0)
    {
        float3 arm=asfloat(pins[base+2].xyz);
        rx=float3(0,arm.z,-arm.y);
        ry=float3(-arm.z,0,arm.x);
        rz=float3(arm.y,-arm.x,0);
        float3 omega,v,dx,da;
#ifdef PX_SURFACE_DYNAMIC
        if(body!=0)
        {
            refs=float(rigidTable[sums+1].w);
            invMass=asfloat(rigidTable[body].w);
            if(link!=0xffffffffu)
            {
                // Links retain world-space angular Jacobians. Deliver
                // impulses to the tree with unit linear scaling.
                invMass=1.f;
                precise float3 unit=float3(linkResponse(p.nodes,p.bodies,link,float3(1,0,0),rx),
                                           linkResponse(p.nodes,p.bodies,link,float3(0,1,0),ry),
                                           linkResponse(p.nodes,p.bodies,link,float3(0,0,1),rz))+m;
                if(!all(isfinite(unit))) { fail(4096); return; }
                inverse=select(unit>0,1.f/unit,float3(0));
            }
            else if(invMass!=0)
            {
                rx=rotateResponse(body,rx);
                ry=rotateResponse(body,ry);
                rz=rotateResponse(body,rz);
                precise float3 unit=float3(sq(rx),sq(ry),sq(rz))+invMass+m;
                inverse=select(unit>0,1.f/unit,float3(0));
            }
            v=asfloat(rigidTable[body+4].xyz);
            omega=asfloat(rigidTable[body+5].xyz);
            dx=asfloat(rigidTable[body+6].xyz);
            da=asfloat(rigidTable[body+7].xyz);
        }
        else
#endif
        {
            v=asfloat(pins[driver+1].xyz);
            omega=asfloat(pins[driver+2].xyz);
            dx=asfloat(pins[driver+3].xyz);
            da=asfloat(pins[driver+4].xyz);
        }
        speed=v+float3(inner(omega,rx),inner(omega,ry),inner(omega,rz));
        if(p.tgs!=0)
        {
            x-=dx;
            x-=float3(inner(da,rx),inner(da,ry),inner(da,rz));
        }
    }
    precise float3 error=p.tgs!=0?fma(fma(-data.xyz,p.bias.xxx,x),rate.xxx,-speed):
                                    fma(-data.xyz*p.bias,rate.xxx,x)-speed;
    precise float3 den=refs/select(inverse>0,inverse,float3(1))-fma(refs,m,-weighted);
    precise float3 impulse=select(inverse>0,error*(1.f/select(inverse>0,den,float3(1))),float3(0));
    precise float3 shift=-p.dt*impulse;
    if(!all(isfinite(shift))) { fail(4096); return; }
#ifdef PX_SURFACE_DYNAMIC
    if(invMass!=0)
    {
        Delta result;
        result.row=sums;
        result.linear=impulse*invMass*refs;
        result.angular=fma(rz,impulse.zzz,fma(rx,impulse.xxx,ry*impulse.y))*refs;
        publish(result);
    }
#endif
    [unroll] for(uint j=0;j<3;++j)
    {
        float factor=split[j]*w[j];
        if(factor>0)
            for(uint k=0;k<3;++k) accumulate(ids[j],k,shift[k]*factor);
    }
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
// Transform once per integrated sphere or capsule. Rounding an intermediate
// actor pose changes the center, and in turn the normal and tangential impulse.
void updateRoundCenter(uint i)
{
    if(i>=p.faceShapes-p.boxes-p.hulls-p.terrain-p.cores) return;
    uint at=shapeBase()+4*(p.planes+i);
    uint key=pins[at+2].y>>2;
    if(key==0) return;
    if(key>p.drivers) { fail(8192); return; }
    uint base=motionBase()+5*(key-1);
    float4 q=asfloat(pins[base+3]);
    if((pins[base].w&0x80000000u)==0 || all(q==0)) return;
    float3 local=asfloat(pins[at+3].yzw)-asfloat(pins[base+1].xyz);
    float3 arm=boxRotate(asfloat(pins[base+4]),local);
    pins[at].xyz=asuint(boxRotate(q,arm)+asfloat(pins[base].xyz));
}
void roundContact(uint i)
{
    if(i>=p.tris*(p.faceShapes-p.boxes-p.hulls-p.terrain-p.cores)) return;
    uint j=i%p.tris,k=i/p.tris;
    uint at=shapeBase()+4*(p.planes+k);
    float4 center=asfloat(pins[at]),mat=asfloat(pins[at+2]);
    uint4 face=pins[triBase()+j];
    if(any(face.xyz>=p.n)) { fail(8192); return; }
    if(filteredTriangle(face.xyz,pins[at+2].y)) return;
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
        writeRow(0x80000000u|j,n,pen,mu,w,asuint(mat.y),fma(-n,mat.www,fma(end-start,hit.yyy,start)));
        return;
    }
    precise float2 st;
    precise float3 witness=closest(center.xyz,a,b,c,st);
    precise float3 v=witness-center.xyz;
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
    writeRow(0x80000000u|j,n,pen,mu,w,asuint(mat.y),fma(-n,mat.www,center.xyz));
}
// The stock vertex path uses spherebox with radius zero, including
// nearest-face selection for a vertex already inside the solid.
void boxVertex(uint i)
{
    if(i>=p.boxes*p.n) return;
    uint j=i%p.n;
    uint at=boxBase(i/p.n);
    if(filtered(j,pins[at+2].y)) return;
    float4 origin=asfloat(pins[at]),q=asfloat(pins[at+1]),mat=asfloat(pins[at+2]);
    float3 h=asfloat(pins[at+3].xyz);
    float3 x=boxRotate(conjugateBox(q),state[j].xyz-origin.xyz);
    float3 r=x-clamp(x,-h,h);
    float d2=sq(r);
    if(!isfinite(d2)) { fail(8192); return; }
    if(d2>=origin.w*origin.w) return;
    float3 n;
    float dist;
    if(all(abs(x)<=h))
    {
        float3 gap=h-abs(x);
        uint k=gap.x<=min(gap.y,gap.z)?0:(gap.y<=gap.z?1:2);
        n=0;
        n[k]=x[k]>=0?1.f:-1.f;
        dist=-gap[k];
    }
    else
    {
        float inv=rsqrt(d2);
        n=r*inv;
        // Preserve the rounded reciprocal square root before taking its inverse.
        dist=inverseLength(inv);
    }
    n=-boxRotate(q,n);
    float mu=friction(mat.x,asfloat(pins[1+j/4][j%4]),asuint(mat.y));
    float pen=(dist-mat.z)+mass(state[2*p.n+j].xyz,n);
    writeRow(j,n,pen,mu,float3(1,0,0),asuint(mat.y),state[j].xyz+n*dist);
}
// Each plane tests the current predicted position of every vertex.
// Compact contacts before the indirect count and solve dispatches.
void generate(uint i)
{
    uint vertices=p.n*p.planes;
    if(i>=vertices)
    {
        uint local=i-vertices;
        if(local<p.n*p.boxes) boxVertex(local);
        else roundContact(local-p.n*p.boxes);
        return;
    }
    uint j=i%p.n,k=i/p.n;
    if(k>=p.planes) return;
    uint at=shapeBase()+4*k;
    if(filtered(j,pins[at+2].y)) return;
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
    writeRow(j,normal,pen,mu,float3(1,0,0),asuint(mat.y),state[j].xyz);
}
// Prescribed velocities stay fixed during a solve. Linear locks affect
// displacement only. Angular locks apply later during pose integration.
void advanceMotion(uint i)
{
    if(i>=p.drivers) return;
    uint base=motionBase()+5*i;
    uint locks=pins[base].w;
    if((locks&0x80000000u)!=0) return;
    float3 v=asfloat(pins[base+1].xyz),omega=asfloat(pins[base+2].xyz);
    if((locks&1)!=0) v.x=0;
    if((locks&2)!=0) v.y=0;
    if((locks&4)!=0) v.z=0;
    pins[base+3].xyz=asuint(fma(v,p.dt.xxx,asfloat(pins[base+3].xyz)));
    pins[base+4].xyz=asuint(fma(omega,p.dt.xxx,asfloat(pins[base+4].xyz)));
}
#ifndef PX_SURFACE_DYNAMIC
// Face contacts can share a vertex even if no two face IDs coincide.
// Link all corners once, then let each vertex own its reduction. Count
// and solve still run one invocation per contact. Row histories and
// attachment contributions stay in their original slots.
bool orderedContacts() { return p.faceShapes!=0 && p.nodes==0; }
uint shiftBase() { return p.n+(p.n+3)/4; }
// Keep the sorted links apart from the read-only shifts. Some SPIR-V
// front ends load all four components for an xyz read. Neighbor vertices
// may still be sorting other corners of the same triangle at that point.
uint rowStride() { return (p.slots+3)/4; }
uint linkAddress(uint link) { return 4*(shiftBase()+3*rowStride())+link-1; }
void saveShift(uint i,float3 shift)
{
    [unroll] for(uint k=0;k<3;++k)
        delta[shiftBase()+k*rowStride()+i/4][i&3]=asuint(shift[k]);
}
float3 loadShift(uint i)
{
    float3 shift;
    [unroll] for(uint k=0;k<3;++k)
        shift[k]=asfloat(delta[shiftBase()+k*rowStride()+i/4][i&3]);
    return shift;
}
uint nextLink(uint link)
{
    uint at=linkAddress(link);
    return delta[at/4][at&3];
}
void setNextLink(uint link,uint value)
{
    uint at=linkAddress(link);
    delta[at/4][at&3]=value;
}
void linkContacts(uint i)
{
    if(i>=min(pins[0].x,p.slots)) return;
    uint at=rowIndex(i),key=pins[at].x;
    bool face=(key>>31)!=0;
    uint local=key&0x7fffffffu;
    if(local>=(face?p.tris:p.n)) { fail(8192); return; }
    uint3 ids=face?pins[triBase()+local].xyz:local.xxx;
    float3 w=face?asfloat(pins[at+2].xyz):float3(1,0,0);
    [unroll] for(uint k=0;k<3;++k)
    {
        if(w[k]==0) continue;
        uint v=ids[k],link=3*i+k+1,old;
        if(v>=p.n) { fail(8192); return; }
        InterlockedExchange(delta[p.n+v/4][v&3],link,old);
        setNextLink(link,old);
    }
}
bool before(uint x,uint y)
{
    uint a=rowIndex((x-1)/3),b=rowIndex((y-1)/3);
    // A SIMD solve visits the three corners in sequence. For a given
    // corner keep a stable triangle, clipping pass and candidate order.
    uint kx=(x-1)%3,ky=(y-1)%3;
    if(kx!=ky) return kx<ky;
    uint id=pins[a].x,other=pins[b].x;
    if((id>>31)!=(other>>31)) return (id>>31)==0;
    if((id>>31)!=0)
    {
        uint xOrder=pins[a+2].w,yOrder=pins[b+2].w;
        // SurfaceBox reserves four triangles per tile batch, pass by
        // pass in descending triangle order. Extend that order to whole
        // batches instead of depending on workgroup completion time.
        bool box=(xOrder>>31)!=0;
        if((xOrder>>31)!=(yOrder>>31)) return !box;
        if(box)
        {
            if((id>>2)!=(other>>2)) return id>other;
            if((xOrder>>8)!=(yOrder>>8)) return xOrder<yOrder;
        }
        if(id!=other) return box?id>other:id<other;
        if(xOrder!=yOrder) return xOrder<yOrder;
        uint3 u=pins[a+2].xyz,v=pins[b+2].xyz;
        [unroll] for(uint k=0;k<3;++k) if(u[k]!=v[k]) return u[k]<v[k];
    }
    uint4 n=pins[a+1],m=pins[b+1];
    uint4 l=n&0x7fffffffu,r=m&0x7fffffffu;
    [unroll] for(uint k=0;k<4;++k) if(l[k]!=r[k]) return l[k]<r[k];
    [unroll] for(uint k=0;k<4;++k) if(n[k]!=m[k]) return n[k]<m[k];
    if(pins[a].z!=pins[b].z) return pins[a].z<pins[b].z;
    if(p.drivers!=0)
    {
        uint4 u=pins[a+3],v=pins[b+3];
        [unroll] for(uint k=0;k<4;++k) if(u[k]!=v[k]) return u[k]<v[k];
    }
    return false;
}
#include "SurfaceIncidence.slangh"
float3 gatherContacts(uint v,float count,float3 sum)
{
    uint head=p.n+v/4,k=v&3;
    uint link=delta[head][k];
    if(link==0) return sum;
    if((link>>31)==0)
    {
        link=orderIncidence(link);
        delta[head][k]=link|0x80000000u;
    }
    else link&=0x7fffffffu;
    precise float massScale=state[2*p.n+v].w*count;
    precise float3 value=sum;
    while(link!=0)
    {
        uint i=(link-1)/3,at=rowIndex(i);
        float weight=(pins[at].x>>31)!=0?asfloat(pins[at+2][(link-1)%3]):1.f;
        precise float factor=weight*massScale;
        precise float3 term=loadShift(i)*factor;
        value=value+term;
        link=nextLink(link);
    }
    return value;
}
#endif
#ifdef PX_SURFACE_DYNAMIC
void solve(uint i,out Delta result)
{
    result=(Delta)0;
#else
void solve(uint i)
{
#endif
    if(i>=p.slots || i>=pins[0].x) return;
#ifndef PX_SURFACE_DYNAMIC
    if(p.stage==7 && orderedContacts()) saveShift(i,0);
#endif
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
    float3 v=0,omega=0,dx=0,da=0,arm=0;
    float clampPen=p.pen;
#ifdef PX_SURFACE_DYNAMIC
    uint body=0,sums=0,link=0xffffffffu;
    float mass=0;
#endif
    if(p.drivers!=0)
    {
        uint4 motion=pins[at+(p.faceShapes!=0?3:2)];
        uint base=motion.w;
        if(base!=0)
        {
            arm=asfloat(motion.xyz);
            clampPen=max(clampPen,asfloat(pins[base+1].w));
#ifdef PX_SURFACE_DYNAMIC
            if(!lookupRigid(base,body,sums,link)) return;
            if(body!=0)
            {
                float4 center=asfloat(rigidTable[body]);
                mass=center.w;
                arm-=center.xyz;
                v=asfloat(rigidTable[body+4].xyz);
                omega=asfloat(rigidTable[body+5].xyz);
                dx=asfloat(rigidTable[body+6].xyz);
                da=asfloat(rigidTable[body+7].xyz);
            }
            else
#endif
            {
                v=asfloat(pins[base+1].xyz);
                omega=asfloat(pins[base+2].xyz);
                dx=asfloat(pins[base+3].xyz);
                da=asfloat(pins[base+4].xyz);
            }
        }
    }
    float3 rel=dx-movement(ids,w);
    float3 inv=float3(state[2*p.n+ids.x].w,state[2*p.n+ids.y].w,state[2*p.n+ids.z].w);
    float invDt=1.f/p.dt;
    float3 rn=wedge(arm,n.xyz);
#ifdef PX_SURFACE_DYNAMIC
    if(body!=0 && link==0xffffffffu) rn=rotateResponse(body,rn);
#endif
    float vn=inner(v,n.xyz)+inner(omega,rn);
    float cn=max(clampPen,(n.w+inner(rel,n.xyz)+inner(da,rn))*invDt)+vn;
    if(!isfinite(cn)) { fail(8192); return; }
    if(p.stage==6)
    {
        if(item.y==0 && cn>=0) return;
        pins[at].y=1;
#ifdef PX_SURFACE_DYNAMIC
        if(body!=0 && mass!=0) InterlockedAdd(rigidTable[sums].w,1);
#endif
        [unroll] for(uint k=0;k<3;++k)
            if(inv[k]!=0 && w[k]>1.e-3f) accumulate(ids[k],3,1.f);
        return;
    }
    if(item.y==0) return;
    float3 masses=inv*asfloat(uint3(delta[ids.x].w,delta[ids.y].w,delta[ids.z].w));
    float unit=inner(w*w,masses);
#ifdef PX_SURFACE_DYNAMIC
    float deformable=unit;
    float refs=0;
    if(body!=0)
    {
        refs=float(rigidTable[sums].w);
        float response=sq(rn)+mass;
        if(link!=0xffffffffu) response=linkResponse(p.nodes,p.bodies,link,n.xyz,rn);
        unit=fma(refs,response,deformable);
    }
#endif
    float mult=unit>0?1.f/unit:0;
    float old=asfloat(item.w);
    float dn=max(-cn*mult,-old);
    float3 right,up,preparedUp;
    femContactBasis(n.xyz,right,up,preparedUp);
    float3 rt=wedge(arm,right),ru=wedge(arm,preparedUp);
#ifdef PX_SURFACE_DYNAMIC
    if(body!=0 && link==0xffffffffu)
    {
        rt=rotateResponse(body,rt);
        ru=rotateResponse(body,ru);
    }
#endif
    float2 velocity=float2(inner(v,right)+inner(omega,rt),inner(v,up)+inner(omega,ru));
    float2 ct=fma(float2(inner(right,rel)+inner(da,rt),inner(up,rel)+inner(da,ru)),invDt.xx,velocity);
    precise float3 tangentVel=fma(right,ct.xxx,up*ct.y);
    float len2=sq(tangentVel);
    float3 tangent=0;
    float df=0;
    if(len2>1.e-14f)
    {
        tangent=tangentVel*rsqrt(len2);
        float2 inverse=mult.xx;
#ifdef PX_SURFACE_DYNAMIC
        if(body!=0)
        {
            float2 response=float2(sq(rt),sq(ru))+mass;
            if(link!=0xffffffffu)
                response=float2(linkResponse(p.nodes,p.bodies,link,right,rt),
                                linkResponse(p.nodes,p.bodies,link,preparedUp,ru));
            response=fma(refs.xx,response,deformable.xx);
            inverse=select(response>0,1.f/response,float2(0));
        }
#endif
        float2 lt=ct*inverse;
        df=-min(sqrt(fma(lt.x,lt.x,lt.y*lt.y)),asfloat(item.z)*abs(dn));
    }
    precise float3 shift=-fma(n.xyz,dn.xxx,tangent*df)*p.dt;
    if(!isfinite(old+dn) || !isfinite(unit) || !all(isfinite(shift))) { fail(8192); return; }
    pins[at].w=asuint(old+dn);
#ifdef PX_SURFACE_DYNAMIC
    if(body!=0 && mass!=0)
    {
        // The common island pass divides by the number of counted rows.
        precise float3 torque=fma(rt,inner(tangent,right).xxx,ru*inner(tangent,up));
        // Round the mass-scaled velocity before multiplying by the
        // reference count, as in FEMCollision::computeRigidChange.
        precise float3 dv=fma(n.xyz,dn.xxx,tangent*df)*mass*refs;
        precise float3 dw=fma(rn,dn.xxx,torque*df)*contactAngularScale(link,refs);
        result.row=sums;
        result.linear=dv;
        result.angular=dw;
    }
#else
    if(orderedContacts())
    {
        saveShift(i,shift);
        return;
    }
#endif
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
#ifdef PX_SURFACE_DYNAMIC
    if(p.stage==11) { updateDirectPrimitive(i); return; }
    if(p.stage<3)
    {
        if(i<p.count) pin(i);
        return;
    }
    Delta result;
    solve(i,result);
    if(p.stage==7)
    {
        uint count=min(pins[0].x,p.slots);
        if(count<=2) publish(result);
        else
        {
            // The CUDA prefix scan combines the last two rows first in
            // a short warp. Right-align the final range in the same tree.
            uint lane=id.x&127u;
            if(i>=(count&~31u)) lane=(lane&96u)|((lane-count)&31u);
            reduceDeltas(lane,result);
        }
    }
#else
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
    if(p.stage==8) { advanceMotion(i); return; }
    if(p.stage==9) { updateRoundCenter(i); return; }
    if(p.stage==10) { if(orderedContacts()) linkContacts(i); return; }
    if(p.stage>=6) { solve(i); return; }
    if(p.stage<3)
    {
        if(i<p.count) pin(i);
        return;
    }
    if(i>=p.n) return;
    if(i==0 && p.nodes!=0)
    {
        uint error=delta[p.n].x;
        if(error!=0) fail(error);
    }
    float4 value=asfloat(delta[i]);
    if(value.w!=0)
    {
        if(orderedContacts()) value.xyz=gatherContacts(i,value.w,value.xyz);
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
#endif
}
