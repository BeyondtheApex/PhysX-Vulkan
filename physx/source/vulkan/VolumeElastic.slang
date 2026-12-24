// SPDX-License-Identifier: Apache-2.0
#include "VolumeConstitutive.slangh"

struct Push
{
    uint bodies,n,tets,m,jacobi,copies;
    uint end0,end1,end2,end3,end4,end5,end6,end7,arity;
    uint stage,row,start,count,first,tgs;
    float invStep;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> data;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> next;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> work;

uint rotations() { return 2*p.n+p.m+p.bodies; }
uint seeds() { return 3*p.bodies+p.n+p.tets+2*p.m+(p.jacobi+3)/4; }
uint record(uint i) { return seeds()+p.bodies+6*i; }
uint lambda(uint t) { return 1+3*p.n+2*t; }
uint slot(uint s) { return lambda(p.tets)+(p.bodies+127)/128+2*s; }
uint endOf(uint v) { return data[record(p.tets)+v/4][v%4]; }
uint partition(uint i)
{
    return uint(i>=p.end0)+uint(i>=p.end1)+uint(i>=p.end2)+uint(i>=p.end3)+
           uint(i>=p.end4)+uint(i>=p.end5)+uint(i>=p.end6);
}
void reject(uint code) { InterlockedOr(work[0].x,code); }
uint body(uint t)
{
    uint lo=0,hi=p.bodies;
    while(lo<hi)
    {
        uint mid=(lo+hi)/2;
        if(data[3*mid].y<=t) lo=mid+1;
        else hi=mid;
    }
    return lo;
}
uint4 corners(uint t,uint b)
{
    uint4 ids=data[3*p.bodies+p.n+t];
    if(b>0) ids+=data[3*b-3].x;
    return ids;
}
Frame inverseRest(uint at)
{
    return frame(asfloat(data[at+2].xyz),asfloat(data[at+3].xyz),asfloat(data[at+4].xyz));
}
bool validUnit(float4 q)
{
    return abs(squared(q.xyz)+q.w*q.w-1)<1.e-3f;
}

// Claim each output exactly once. The write slots double as a transient
// table of source vertex IDs and partition numbers until the first solve.
void claim(uint i)
{
    if(i<p.n)
    {
        uint end=endOf(i),start=0;
        if(i>0) start=endOf(i-1);
        if(end<=start || end>p.copies || (i+1==p.n && end!=p.copies)) reject(128);
    }
    if(i>=p.tets) return;
    uint at=record(i);
    uint4 meta=data[at],outSlots=data[at+1];
    uint t=meta.x;
    if(t>=p.tets || meta.y>15 || any(outSlots>=4*p.tets+p.copies)) { reject(128); return; }
    uint b=body(t);
    uint4 ids=corners(t,b);
    float4 mat=asfloat(data[at+5]);
    float4 q=asfloat(next[rotations()+t]);
    Frame rest=inverseRest(at);
    float det=determinant(rest);
    if(!all(isfinite(mat)) || any(mat.xyz<0) || mat.y>.5f || (mat.w!=0 && mat.w!=1) ||
       !isfinite(det) || (det<=0 && frobenius(rest)!=0) ||
       !validUnit(asfloat(data[seeds()+b])) || (any(q!=0) && !validUnit(q)))
    { reject(256); return; }
    uint prior;
    InterlockedOr(work[lambda(t)+1].w,1,prior);
    if(prior!=0) reject(128);
    for(uint j=0;j<4;++j)
    {
        uint dst=slot(outSlots[j]);
        InterlockedExchange(work[dst].x,ids[j]+1,prior);
        if(prior!=0) reject(128);
        else work[dst].y=partition(i);
    }
}

void verify(uint i)
{
    if(i<p.n)
    {
        uint start=0;
        if(i>0) start=endOf(i-1);
        for(uint k=start;k<endOf(i);++k)
            if(work[slot(4*p.tets+k)].x!=i+1) reject(128);
    }
    if(i>=p.tets) return;
    uint2 meta=data[record(i)].xy;
    uint4 ids=corners(meta.x,body(meta.x));
    for(uint j=0;j<4;++j)
    {
        uint2 source=work[slot(i+j*p.tets)].xy;
        if((meta.y&(1u<<j))!=0)
        {
            if(source.x!=ids[j]+1 || source.y>=partition(i)) reject(128);
        }
        else if(source.x!=0) reject(128);
    }
}

void solve(uint i)
{
    uint at=record(i);
    uint2 meta=data[at].xy;
    uint t=meta.x,b=body(t);
    if((data[3*b+1].x&1)!=0) return;
    uint4 ids=corners(t,b);
    uint4 outSlots=data[at+1];
    float4 x[4],v[4];
    [unroll] for(uint j=0;j<4;++j)
    {
        uint src=slot(i+j*p.tets);
        if((meta.y&(1u<<j))!=0)
        {
            x[j]=asfloat(work[src]);
            v[j]=asfloat(work[src+1]);
        }
        else
        {
            x[j]=asfloat(next[ids[j]]);
            v[j]=asfloat(next[p.n+ids[j]]);
        }
    }
    Frame edges=frame(x[1].xyz-x[0].xyz,x[2].xyz-x[0].xyz,x[3].xyz-x[0].xyz);
    Frame rest=inverseRest(at);
    float4 q=asfloat(next[rotations()+t]);
    if(all(q==0)) q=asfloat(data[seeds()+b]);
    q=polar(product(edges,rest),q,p.first!=0?100:4);
    if(!validUnit(q)) { reject(512); return; }
    next[rotations()+t]=asuint(q);
    Rates rates={v[0],v[1],v[2],v[3]};
    float2 sum=asfloat(work[lambda(t)].xy);
    Frame delta=project(edges,rest,q,asfloat(data[at+5]),rates,p.invStep,sum);
    if(!all(isfinite(sum))) reject(512);
    if(p.tgs==0) work[lambda(t)].xy=asuint(sum);
    float3 corrections[4]={opposite(delta),delta.x,delta.y,delta.z};
    [unroll] for(uint k=0;k<4;++k)
    {
        precise float3 shift=corrections[k]*x[k].w;
        float3 pos=x[k].xyz+shift;
        float3 vel=fma(shift,p.invStep.xxx,v[k].xyz);
        if(!all(isfinite(pos)) || !all(isfinite(vel))) reject(512);
        uint dst=slot(outSlots[k]);
        work[dst]=asuint(float4(pos,x[k].w));
        work[dst+1]=asuint(float4(vel,v[k].w));
    }
}

void average(uint i)
{
    uint b=work[1+2*p.n+i].x;
    float4 x=asfloat(next[i]);
    if((data[3*b+1].x&1)!=0 || x.w==0) return;
    uint start=0;
    if(i>0) start=endOf(i-1);
    uint end=endOf(i);
    float3 sum=0;
    for(uint j=start;j<end;++j) sum+=asfloat(work[slot(4*p.tets+j)].xyz)-x.xyz;
    precise float3 dx=sum*(1.f/float(end-start));
    float3 pos=x.xyz+dx;
    float3 vel=fma(dx,p.invStep.xxx,asfloat(next[p.n+i].xyz));
    float3 displacement=asfloat(work[1+i].xyz)+dx;
    if(!all(isfinite(pos)) || !all(isfinite(vel)) || !all(isfinite(displacement))) reject(512);
    next[i]=asuint(float4(pos,x.w));
    next[p.n+i]=asuint(float4(vel,x.w));
    work[1+i].xyz=asuint(displacement);
}

#include "VolumeVoxel.slangh"

groupshared uint status;
[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    if(lane==0)
    {
        uint error;
        InterlockedOr(work[0].x,0,error);
        status=error;
    }
    GroupMemoryBarrierWithGroupSync();
    uint i=group.y*p.row+128*group.x+lane;
    if(status!=0 || i>=p.count) return;
    if(p.stage==0) claim(i);
    if(p.stage==1) verify(i);
    if(p.stage==2) solve(p.start+i);
    if(p.stage==3) average(i);
    if(p.stage==4) claimVoxel(i);
    if(p.stage==5) verifyVoxel(i);
    if(p.stage>=6) solveVoxel(p.start+i,p.stage==7);
}
