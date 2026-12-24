// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// femClothPrimitives.cu, FEMClothConstraintPrep.cu, FEMClothExternalSolve.cu
// and ps_accumulateFEMParticleDeltaVLaunch in particlesystem.cu.
struct Push
{
    uint n,capacity,live,groups,materials,stride,x,y,z;
    uint batch,first,faces,rows,limit,clothDelta,particleDelta;
    float cell,dt,contact,rest,surfaceRest;
    uint stage,row;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> state;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> data;
// Sorted grid and particle metadata for detection, sorted grid and
// unsorted scratch for projection, and status words for error propagation.
[[vk::binding(2,0)]] StructuredBuffer<uint> grid;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> other;

void fail() { InterlockedOr(data[0].x,4096); }
float4 loadGrid(uint i)
{
    uint j=4*i;
    return asfloat(uint4(grid[j],grid[j+1],grid[j+2],grid[j+3]));
}
float dot3(float3 x,float3 y) { return fma(x.z,y.z,fma(x.x,y.x,x.y*y.y)); }
float4 interpolate(uint3 v,float3 w)
{
    uint i=2*p.n;
    return fma(state[i+v.z],w.zzzz,fma(state[i+v.x],w.xxxx,state[i+v.y]*w.y));
}
float3 closest(float3 x,float3 a,float3 b,float3 c,float3 ab,float3 ac)
{
    float d1=dot3(ab,x-a),d2=dot3(ac,x-a);
    if(d1<=0 && d2<=0) return a;
    float d3=dot3(ab,x-b),d4=dot3(ac,x-b);
    if(d3>=0 && d4<=d3) return b;
    float vc=fma(d1,d4,-d3*d2);
    if(vc<=0 && d1>=0 && d3<=0) return fma(ab,(d1/(d1-d3)).xxx,a);
    float d5=dot3(ab,x-c),d6=dot3(ac,x-c);
    if(d6>=0 && d5<=d6) return c;
    float vb=fma(d5,d2,-d1*d6);
    if(vb<=0 && d2>=0 && d6<=0) return fma(ac,(d2/(d2-d6)).xxx,a);
    float va=fma(d3,d6,-d5*d4);
    if(va<=0 && d4>=d3 && d5>=d6) return fma(c-b,((d4-d3)/((d4-d3)+(d5-d6))).xxx,b);
    float inv=1.f/(va+vb+vc);
    return fma(ac,(vc*inv).xxx,fma(ab,(vb*inv).xxx,a));
}
void detect(uint i,uint4 face,float3 a,float3 b,float3 c)
{
    float4 pos=loadGrid(i);
    float3 ab=b-a,ac=c-a;
    float3 point=closest(pos.xyz,a,b,c,ab,ac);
    float3 v=pos.xyz-point;
    float d2=dot3(v,v);
    if(d2>p.contact*p.contact) return;
    if(!(d2>0) || !isfinite(d2)) { fail(); return; }
    float d=sqrt(d2);
    float3 normal=v*(1.f/d);
    float aa=dot3(ab,ab),bb=dot3(ac,ac),cc=dot3(ab,ac);
    float da=dot3(point-a,ab),db=dot3(point-a,ac);
    float det=fma(aa,bb,-cc*cc);
    float y=fma(bb,da,-cc*db)/det,z=fma(aa,db,-cc*da)/det;
    float3 weights=float3(1.f-y-z,y,z);
    float4 cloth=interpolate(face.xyz,weights);
    float4 particle=loadGrid(3*p.capacity+i);
    // Preparation uses the opposite normal to the solve. CUDA first
    // subtracts both shape offsets and then the surface rest distance.
    precise float error=d-p.rest+dot3(normal,cloth.xyz-particle.xyz)-p.surfaceRest;
    float sum=particle.w+cloth.w;
    float inv=sum>0?1.f/sum:0.f;
    uint group=grid[16*p.capacity+i]&0xfffffu;
    if(group>=p.groups) { fail(); return; }
    uint material=other[1+p.capacity+group];
    if(material>=p.materials) { fail(); return; }
    float friction=.5f*(asfloat(face.w)+asfloat(other[1+p.capacity+p.groups+material*p.stride]));
    if(!all(isfinite(weights)) || !isfinite(error) || !isfinite(inv) || !isfinite(friction)) { fail(); return; }
    uint index;
    InterlockedAdd(data[0].y,1,index);
    // SceneSurfaces::ContactOverflow requests a rollback of the entire
    // mixed frame. Do not classify an exhausted budget as a solver error.
    if(index>=p.limit) { InterlockedOr(data[0].x,0x4000u); return; }
    uint row=p.rows+4*index;
    data[row]=uint4(face.xyz,i);
    data[row+1]=asuint(float4(weights,inv));
    data[row+2]=asuint(float4(-normal,error));
    data[row+3]=asuint(float4(0,0,friction,0));
}
void query(uint faceId,uint lane)
{
    if(faceId>=p.faces) return;
    uint errors;
    InterlockedOr(data[0].x,0,errors);
    if(errors!=0) return;
    if(other[0]!=p.live) { fail(); return; }
    uint4 face=data[p.first+faceId];
    if(any(face.xyz>=p.n)) { fail(); return; }
    float3 a=state[face.x].xyz,b=state[face.y].xyz,c=state[face.z].xyz;
    // Query each wrapped bucket at most once. Large boxes are cheaper
    // to test against the compact array than the entire sparse grid.
    float3 lo=floor((min(a,min(b,c))-p.contact)/p.cell);
    float3 hi=floor((max(a,max(b,c))+p.contact)/p.cell);
    uint3 dim=uint3(p.x,p.y,p.z);
    if(!all(isfinite(lo)) || !all(isfinite(hi))) { fail(); return; }
    uint3 extent=uint3(min(float3(dim),hi-lo+1.f));
    uint cells=extent.x*extent.y*extent.z;
    // With bit-mask hashing only the trailing contiguous bits are
    // guaranteed unique. A wider range can visit a bucket twice.
    uint3 uniqueSpan=dim&(0u-dim);
    if(cells>=p.live || any(extent>uniqueSpan) || any(abs(lo)>=8388608.f) || any(abs(hi)>=8388608.f))
    {
        for(uint i=lane;i<p.live;i+=128) detect(i,face,a,b,c);
        return;
    }
    for(uint k=lane;k<cells;k+=128)
    {
        uint yz=k/extent.x;
        uint3 cell=(uint3(int3(lo))+uint3(k%extent.x,yz%extent.y,yz/extent.y))&(dim-1);
        uint offset=20*p.capacity+(cell.z*p.y+cell.y)*p.x+cell.x;
        uint first=grid[offset];
        if(first==0xffffffffu) continue;
        uint end=grid[offset+p.x*p.y*p.z];
        if(first>=end || end>p.live) { fail(); return; }
        for(uint i=first;i<end;++i) detect(i,face,a,b,c);
    }
}
void accumulate(uint index,float3 change)
{
    float4 value=float4(change,1.f);
    for(uint j=0;j<4;++j)
    {
        uint old;
        InterlockedOr(data[index][j],0,old);
        for(;;)
        {
            precise float next=asfloat(old)+value[j];
            if(!isfinite(next)) { fail(); return; }
            uint seen;
            InterlockedCompareExchange(data[index][j],old,asuint(next),seen);
            if(old==seen) break;
            old=seen;
        }
    }
}
void project(uint index)
{
    uint row=p.rows+4*index;
    uint4 ids=data[row];
    float4 w=asfloat(data[row+1]),normal=asfloat(data[row+2]),force=asfloat(data[row+3]);
    float4 particle=loadGrid(3*p.capacity+ids.w);
    if(particle.w==0) return;
    precise float3 delta=interpolate(ids.xyz,w.xyz).xyz-particle.xyz;
    float distance=dot3(delta,normal.xyz);
    float3 tangent=fma(-normal.xyz,distance.xxx,delta);
    float len=sqrt(dot3(tangent,tangent));
    if(len>0) tangent*=1.f/len;
    float df=max(-force.x,-(normal.w+distance)*w.w);
    force.x+=df;
    float friction=min(fma(len,w.w,force.y),force.x*force.z)-force.y;
    force.y+=friction;
    // The particle projection rounds the normal term before adding
    // tangential friction, while the cloth rounds the friction term.
    precise float3 normalForce=normal.xyz*df;
    precise float3 change=fma(normal.xyz,df.xxx,-tangent*friction);
    float3 reaction=fma(tangent,friction.xxx,-normalForce);
    if(!all(isfinite(change)) || !all(isfinite(force))) { fail(); return; }
    data[row+3]=asuint(force);
    // Both CUDA projections have identical force histories. The surface
    // counts all nonzero weights, the particle counts only active impulses.
    precise float3 surfaceDelta=change*.7f;
    [unroll] for(uint j=0;j<3;++j)
    {
        float mass=state[ids[j]].w;
        if(mass>0 && abs(w[j])>1.e-6f) accumulate(p.clothDelta+ids[j],surfaceDelta*mass*w[j]);
    }
    if(df!=0 || friction!=0) accumulate(p.particleDelta+ids.w,reaction*particle.w*.7f);
}
void applyParticle(uint i)
{
    float4 result=asfloat(data[p.particleDelta+i]);
    if(result.w==0) return;
    uint j=12*p.capacity+4*i;
    float3 delta=asfloat(uint3(other[j],other[j+1],other[j+2]))+result.xyz*(1.f/result.w);
    if(!all(isfinite(delta))) fail();
    other[j]=asuint(delta.x); other[j+1]=asuint(delta.y); other[j+2]=asuint(delta.z);
    data[p.particleDelta+i]=0;
}
void applySurface(uint i)
{
    if(i==0)
    {
        uint errors;
        InterlockedOr(data[0].x,0,errors);
        InterlockedOr(other[0],errors);
    }
    float4 value=asfloat(data[p.clothDelta+i]);
    if(value.w==0) return;
    precise float3 dx=value.xyz*(1.f/value.w);
    float3 pos=state[i].xyz+dx;
    float3 vel=fma(dx,(1.f/p.dt).xxx,state[p.n+i].xyz);
    float3 accumulated=state[2*p.n+i].xyz+dx;
    if(!all(isfinite(pos)) || !all(isfinite(vel)) || !all(isfinite(accumulated))) { InterlockedOr(other[0],4096); return; }
    state[i].xyz=pos;
    state[p.n+i].xyz=vel;
    state[2*p.n+i].xyz=accumulated;
    data[p.clothDelta+i]=0;
}
[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex,uint3 id:SV_DispatchThreadID)
{
    if(p.stage==0)
    {
        if(lane==0 && (grid[0]!=0 || other[0]!=0)) fail();
        return;
    }
    if(p.stage==1) { query(group.x+p.row*group.y,lane); return; }
    uint begin=p.batch==1?0:data[p.batch-1].w;
    if(p.stage==2)
    {
        if(lane==0)
        {
            uint end=min(data[0].y,p.limit);
            uint groups=(end-begin+127)/128;
            uint height=max((groups+65534)/65535,1u);
            data[p.batch]=uint4((groups+height-1)/height,height,1,end);
        }
        return;
    }
    if(p.stage==3)
    {
        uint i=begin+id.x+128*data[p.batch].x*id.y;
        if(i<data[p.batch].w) project(i);
        return;
    }
    uint i=id.x+p.row*id.y;
    if(p.stage==4) { if(i<p.live) applyParticle(i); return; }
    if(i<p.n) applySurface(i);
}
