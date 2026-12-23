// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"

struct Params {
    uint capacity,count,vertices,stagedBase;
    uint rowSize,commit,firstDynamic,flagsBase;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> scene;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> tracking;
[[vk::binding(2,0)]] StructuredBuffer<uint4> shapes;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> results;
static const uint INVALID_SHAPE=1u<<27;

float4 staged(uint k)
{
    return asfloat(uint4(tracking[k],tracking[k+1],tracking[k+2],tracking[k+3]));
}

float3 extent(float3 x,float3 y,float3 z,float3 e)
{
    precise float3 d=abs(x*e.x)+abs(y*e.y)+abs(z*e.z);
    return d;
}

bool unitRotation(float4 q)
{
    return abs(length(q)-1.0)<0.001;
}

bool computeBounds(uint k,float4 q,float3 pos,out float3 lo,out float3 hi)
{
    uint type=shapes[k+2].w;
    uint count=shapes[k+4].w;
    float3 a=asfloat(shapes[k+2].xyz),b=asfloat(shapes[k+3].xyz);
    lo=hi=0;
    if(type>=11 || !all(isfinite(a)) || !all(isfinite(b)) || any(b<a) || (type!=5 && count!=0)) return false;
    if(type==0) // sphere
    {
        lo=pos+a;
        hi=pos+b;
        return true;
    }
    if(type==2) // capsule along local X, PxQuat::getBasisVector0
    {
        float radius=b.y,halfHeight=b.x-b.y;
        if(radius<0 || halfHeight<0) return false;
        float3 axis=mad(q.xyz,2*q.x,float3(mad(q.w,2*q.w,-1.0),q.z*(2*q.w),-q.y*(2*q.w)));
        float3 e=mad(abs(axis),halfHeight,float3(radius));
        lo=pos-e;
        hi=pos+e;
        return true;
    }
    float3 rx,ry,rz;
    rotationRows(q,rx,ry,rz);
    float3 x=float3(rx.x,ry.x,rz.x),y=float3(rx.y,ry.y,rz.y),z=float3(rx.z,ry.z,rz.z);
    if(type==5 && count!=0)
    {
        // Compatible convex meshes use vertex bounds, including oriented
        // non-uniform scaling R^T diag(scale) R in the shape frame.
        uint first=shapes[k+3].w;
        if(first>p.vertices || count>p.vertices-first) return false;
        float3 scale=asfloat(shapes[k+4].xyz);
        if(!all(isfinite(scale)) || any(scale<=0)) return false;
        if(any(scale!=1.0))
        {
            float4 rotation=asfloat(shapes[k+5]);
            if(!unitRotation(rotation)) return false;
            float3 u,v,w;
            rotationRows(rotation,u,v,w);
            precise float3 sx=u*scale.x,sy=v*scale.y,sz=w*scale.z;
            float3 cx=transform(sx,sy,sz,float3(u.x,v.x,w.x));
            float3 cy=transform(sx,sy,sz,float3(u.y,v.y,w.y));
            float3 cz=transform(sx,sy,sz,float3(u.z,v.z,w.z));
            float3 xx=transform(x,y,z,cx),yy=transform(x,y,z,cy);
            z=transform(x,y,z,cz);
            x=xx; y=yy;
        }
        lo=float3(3.402823466e+38);
        hi=-lo;
        for(uint j=0;j<count;++j)
        {
            float3 pt=transform(x,y,z,asfloat(shapes[p.count*6+first+j].xyz));
            if(!all(isfinite(pt))) return false;
            lo=min(lo,pt); hi=max(hi,pt);
        }
        lo+=pos; hi+=pos;
        return true;
    }
    // Box uses its half extents. Other geometry, including meshes without
    // a GPU hull, follows PxBounds3::transformFast with a nonzero center.
    float3 center=pos;
    float3 e=b;
    if(type!=3)
    {
        center+=rotate(q,(a+b)*0.5);
        e=(b-a)*0.5;
    }
    float3 d=extent(x,y,z,e);
    lo=center-d; hi=center+d;
    return true;
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.y*p.rowSize+tid.x;
    if(i>=p.count) return;
    uint k=i*6,node=shapes[k+1].w;
    if(node==0xffffffffu) return;
    if(node>=p.capacity)
    {
        if(p.commit==0) InterlockedOr(tracking[0],INVALID_SHAPE);
        return;
    }
    uint b=node*14;
    if(p.stagedBase!=0)
    {
        if((tracking[1+(node>>5)]&(1u<<(node&31)))==0) return;
    }
    else
    {
        uint slot=scene[p.capacity*14+node*3].x;
        if(slot==0xffffffffu || slot<p.firstDynamic) return;
    }
    uint dst=i*4,tmp=dst+p.count*4;
    if(p.commit!=0)
    {
        if(tracking[0]!=0) return;
        for(uint j=0;j<4;++j) results[dst+j]=results[tmp+j];
        return;
    }

    uint base=p.stagedBase+node*8;
    float4 worldQ;
    float3 worldP;
    if(p.stagedBase!=0) { worldQ=staged(base); worldP=staged(base+4).xyz; }
    else { worldQ=asfloat(scene[b+7]); worldP=asfloat(scene[b+8].xyz); }
    float4 actor=asfloat(scene[b+9]),local=asfloat(shapes[k]);
    float3 offset=asfloat(shapes[k+1].xyz)-asfloat(scene[b+10].xyz);
    float4 q=product(worldQ,product(float4(-actor.xyz,actor.w),local));
    float3 pos=worldP+rotate(worldQ,rotateInv(actor,offset));
    float3 lo,hi;
    if((tracking[p.flagsBase+node]&1)==0 || !unitRotation(local) || !unitRotation(actor) ||
       !all(isfinite(q)) || !all(isfinite(pos)) || !computeBounds(k,q,pos,lo,hi) ||
       !all(isfinite(lo)) || !all(isfinite(hi)) || any(lo>hi))
    {
        InterlockedOr(tracking[0],INVALID_SHAPE);
        return;
    }
    results[tmp]=asuint(q);
    results[tmp+1]=uint4(asuint(pos),0);
    results[tmp+2]=asuint(float4(lo,hi.x));
    results[tmp+3]=uint4(asuint(hi.yz),1,1);
}
