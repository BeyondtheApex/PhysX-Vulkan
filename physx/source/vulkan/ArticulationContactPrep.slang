// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_CONTACT_PREP
#include "ArticulationMath.slangh"

// The rigid angular velocity at preparation is in world coordinates.
// During solve its angular Jacobian is in sqrt-inertia space. Links
// stay in world coordinates and use all six spatial response columns.
struct Endpoint
{
    uint index;
    bool link,kinematic;
    float4 q;
    float3 pos;
    Pair v;
    Mat inertia;
    float mass,clampSpeed,limit,slop,cfm;
};
uint manifold(uint i) { return 8*p.bodies+p.links+7*i; }
uint point(uint i) { return manifold(p.patches)+2*i; }
uint cache(uint i) { return point(p.points)+10*i; }
float4 load(uint at) { return asfloat(source[at]); }

Endpoint endpoint(uint index)
{
    Endpoint b=(Endpoint)0;
    b.link=index>=p.bodies;
    if(b.link)
    {
        b.index=index-p.bodies;
        b.pos=links[b.index].position.xyz;
        b.q=links[b.index].rotation;
        b.v=readPair(accelBase(b.index)+4);
        b.cfm=asfloat(scratch[responseBase(b.index)+9].x);
        float2 limits=load(8*p.bodies+b.index).xy;
        b.clampSpeed=limits.x;
        b.slop=limits.y;
        b.limit=3.402823466e+38;
    }
    else
    {
        uint k=8*index;
        b.index=index;
        b.pos=load(k).xyz;
        b.q=load(k+1);
        b.kinematic=source[k+7].z!=0;
        b.limit=load(k+7).x;
        b.clampSpeed=-3.402823466e+38;
        if(index!=0)
        {
            b.v=pairOf(load(k+3).xyz,load(k+2).xyz);
            b.clampSpeed=load(k+3).w;
            b.slop=load(k+7).y;
            if(!b.kinematic)
            {
                b.mass=load(k+2).w;
                b.inertia=columns(load(k+4).xyz,load(k+5).xyz,load(k+6).xyz);
            }
        }
    }
    return b;
}
bool valid(Endpoint b)
{
    float norm=mad(b.q.w,b.q.w,inner(b.q.xyz,b.q.xyz));
    return all(isfinite(b.pos)) && abs(norm-1)<.01 && all(isfinite(b.v.top)) &&
        all(isfinite(b.v.bottom)) && all(isfinite(float4(b.mass,b.clampSpeed,b.limit,b.slop))) &&
        isfinite(b.cfm) && b.mass>=0 && b.limit>=0 && b.slop>=0 && all(isfinite(b.inertia.x)) &&
        all(isfinite(b.inertia.y)) && all(isfinite(b.inertia.z));
}
bool validate(uint i,uint m,uint c,uint4 ids,uint first,uint n,uint anchors)
{
    if((p.flags&1)!=0)
    {
        // Fixed slots from device gather. The host checked the capacity
        // product in 64 bits. Neither read nor validate the padding.
        uint stride=p.points/p.patches;
        if(first!=i*stride || n>stride) return false;
    }
    else
    {
        uint end=i+1<p.patches?source[m+9].x:p.points;
        if((i==0 && first!=0) || first>end || end>p.points || n!=end-first) return false;
    }
    if(ids.x==ids.y || max(ids.x,ids.y)>=p.bodies+p.links || max(ids.x,ids.y)<p.bodies ||
       anchors>2 || (n==0 && anchors!=0) || (ids.w&~31u)!=0 ||
       ((ids.w&8)!=0 && anchors!=0)) return false;
    if(i>=p.patches-p.patchCount)
    {
        // The static suffix is ordered by absolute link index. Keep
        // the original order of constraints within a link.
        uint other=min(ids.x,ids.y);
        if(other>=p.bodies || (other!=0 && source[8*other+7].z==0)) return false;
        if(i>p.patches-p.patchCount)
        {
            uint2 prev=source[m-7].xy;
            if(max(prev.x,prev.y)>max(ids.x,ids.y)) return false;
        }
    }
    else if(i>=p.firstPatch)
    {
        if(min(ids.x,ids.y)<p.bodies) return false;
        uint a=links[ids.x-p.bodies].tree;
        if(a!=links[ids.y-p.bodies].tree) return false;
        if(i>p.firstPatch)
        {
            uint prev=source[m-7].x;
            if(prev<p.bodies || prev>=p.bodies+p.links) return false;
            if(links[prev-p.bodies].tree>a) return false;
        }
    }
    if(!valid(endpoint(ids.x)) || !valid(endpoint(ids.y))) return false;
    if(n==0) return true;
    float4 normal=load(m+3),material=load(m+4),factor=load(m+5);
    float2 torsion=load(m+6).xy;
    if(!all(isfinite(normal)) || abs(inner(normal.xyz,normal.xyz)-1.f)>.01f ||
       !all(isfinite(material)) || !all(isfinite(factor)) ||
       !all(isfinite(torsion)) || any(torsion<0) || any(factor<0) || any(material.yzw<0)) return false;
    for(uint j=0;j<n;++j)
    {
        uint at=point(first+j);
        if(!all(isfinite(load(at))) || !all(isfinite(load(at+1))) || load(at+1).w<0) return false;
    }
    for(uint j=0;j<anchors;++j)
        if(!all(isfinite(load(c+2+j).xyz)) || !all(isfinite(load(c+4+j).xyz)) ||
           ((ids.w&2)!=0 && source[c+8][2+j]>=n)) return false;
    return true;
}
float3 filtered(float3 v,float threshold)
{
    return select(abs(v)<threshold,float3(0),v);
}
float response(Endpoint b,float3 n,inout float3 arm,float2 scale,float signValue,uint at)
{
    float3 lin=n*(signValue*scale.x),ang=arm*(signValue*scale.y);
    Pair dv=(Pair)0;
    if(b.link) dv=combinedVelocity(b.index,pairOf(lin,ang));
    else if(b.index!=0 && !b.kinematic)
    {
        arm=apply(trans(b.inertia),arm);
        // PxSpatialMatrix multiplies the scaled torque in column order.
        dv.top=mad(b.inertia.z,ang.zzz,mad(b.inertia.y,ang.yyy,b.inertia.x*ang.x));
        dv.bottom=lin*b.mass;
    }
    spatial(at,dv.top,dv.bottom);
    // CUDA rounds the x product first for B's linear term.
    // Both angular terms and A's linear response round the y product first.
    float linear=signValue<0?inner(dv.bottom.yxz,n.yxz):inner(dv.bottom,n);
    return signValue*(inner(dv.top,arm)+linear);
}
float2 prepareResponse(Endpoint a,Endpoint b,float3 n,inout float3 ra,inout float3 rb,float4 factors,uint r)
{
    float x=response(a,n,ra,factors.xy,1,r+4);
    float y=response(b,n,rb,factors.zw,-1,r+6);
    return float2(x,y);
}

#include "LinkJointPrep.slangh"

void prepare(uint i,uint m,uint c,uint4 ids,uint first,uint n,uint anchors)
{
    uint h=contactBase(i),begin=first+4*i;
    uint r=contactRow(begin);
    scratch[h]=ids;
    scratch[h+1]=uint4(source[m+1].xy,begin,n);
    for(uint k=2;k<9;++k) scratch[h+k]=0;
    if(n==0) return;
    Endpoint a=endpoint(ids.x),b=endpoint(ids.y);
    float4 axis=load(m+3),mat=load(m+4),scales=load(m+5);
    float2 torsion=load(m+6).xy;
    float3 normal=axis.xyz;
    float clampSpeed=max(a.clampSpeed,b.clampSpeed),slop=max(a.slop,b.slop);
    float vn0=inner(normal,a.v.bottom),vn1=inner(normal,b.v.bottom);
    float vn=vn0-vn1,cfm=max(a.cfm,b.cfm);
    bool tgs=p.tgs!=0;
    bool twist=tgs && anchors==1 && any(torsion!=0);
    float frictionScale=anchors==2?.5:1;
    float dt=p.gravityDt.w,invTotal=1.0/dt,step=p.stepDt;
    float minimum=0,depth=0;
    // The two reserved fields hold activity and the kinematic mask.
    uint kinematic=uint(a.kinematic)|(uint(b.kinematic)<<1);
    scratch[h+2]=uint4(2*anchors+uint(twist),0,0,p.groups!=0?kinematic:0);
    put(h+3,scales.xzyw);
    put(h+4,float4(normal,mat.y*frictionScale));
    put(h+7,float4(clampSpeed,tgs?axis.w*step:axis.w,p.contactBias,
                   tgs && (ids.w&4)==0?p.invDt:0));
    for(uint j=0;j<n;++j,r+=8)
    {
        float4 pt=load(point(first+j)),target=load(point(first+j)+1);
        float3 ra=orderedCross(pt.xyz-a.pos,normal),rb=orderedCross(pt.xyz-b.pos,normal);
        float angular=inner(ra,a.v.top)-inner(rb,b.v.top);
        float threshold=slop*(vn==0?1:max(1.0,angular/vn));
        ra=filtered(ra,threshold);
        rb=filtered(rb,threshold);
        float v0=vn0+inner(a.v.top,ra),v1=vn1+inner(b.v.top,rb),speed=v0-v1;
        float2 resp=prepareResponse(a,b,normal,ra,rb,scales,r);
        float unit=resp.x+resp.y;
        float multiplier=unit>0?1.0/(unit+cfm):0;
        float limit=min(target.w,min(a.limit,b.limit));
        float pen=pt.w-mat.x;
        depth=min(depth,pen);
        float penetrationSpeed=pen*invTotal;
        bool colliding=-speed>penetrationSpeed;
        bool bounce=axis.w>(tgs?1e-5:0) && speed<p.bounce && colliding;
        precise float rebound=(bounce?-speed:0)*axis.w;
        float tv=inner(normal,target.xyz)+rebound;
        float prescribed=tv;
        if(tgs?a.kinematic:!a.link) tv-=v0;
        if(tgs?b.kinematic:!b.link) tv+=v1;
        bool separated=tgs?pen>0:pen>=0;
        float coefficient=0,bias=separated?-p.invDt:-p.invDt*p.contactBias;
        if(axis.w<0)
        {
            bool damping=(!separated || (tgs?-speed*dt>pen:colliding));
            float spring=step*axis.w;
            coefficient=step*((damping?mat.w:0)-spring);
            bool accel=(ids.w&16)!=0;
            float scale=accel?1:unit;
            float x=1.0/mad(coefficient,scale,1.0);
            multiplier=x*coefficient*(accel?multiplier:1);
            bias=spring*x*scale;
        }
        if(tgs)
        {
            float error=bounce?mad(dt+pen/speed,prescribed,pen):pen;
            minimum+=max((prescribed+mad(-pen,invTotal,-speed))*multiplier,0.0);
            put(r,float4(ra,coefficient));
            put(r+1,float4(rb,tv));
            put(r+2,float4(resp,0,error));
            put(r+3,float4(limit,bias,0,0));
        }
        else
        {
            float scaled=bounce?0:separated?penetrationSpeed:max(clampSpeed,pen*(p.invDt*p.contactBias));
            float c0=axis.w<0?coefficient:tv-scaled;
            float c1=axis.w<0?-(step*axis.w)*pen:tv-max(0.0,scaled);
            minimum+=max((prescribed-(speed+max(penetrationSpeed,0.0)))*multiplier,0.0);
            put(r,float4(ra,tv));
            put(r+1,float4(rb,limit));
            put(r+2,float4(resp,0,c0));
            put(r+3,float4(c1,0,0,0));
        }
    }
    put(h+8,float4(cfm,.25*(minimum/float(n)),0,0));
    float3 t0=0,t1=0;
    if(anchors!=0)
    {
        float3 v=a.v.bottom-b.v.bottom;
        float3 t=mad(normal,-inner(normal,v),v);
        if(inner(t,t)<=.0001)
            t=abs(normal.x)<.70710678?float3(0,-normal.z,normal.y):float3(-normal.y,normal.x,0);
        float len=inner(t,t);
        precise float magnitude=sqrt(len);
        precise float inv=1.0/max(magnitude,1.17549435e-38);
        t0=magnitude>0?t*inv:float3(0);
        t1=orderedCross(normal,t0);
    }
    put(h+5,float4(t0,mat.z*frictionScale));
    put(h+6,float4(t1,twist?max(torsion.y,sqrt(-depth*torsion.x)):0));
    for(uint j=0;j<anchors;++j)
    {
        float3 armA=rotate(a.q,load(c+2+j).xyz),armB=rotate(b.q,load(c+4+j).xyz);
        float3 error=tgs?(armA-armB)+(a.pos-b.pos):(armA+a.pos)-(armB+b.pos);
        uint id=(ids.w&2)!=0?source[c+8][2+j]:0;
        float3 target=load(point(first+id)+1).xyz;
        [unroll] for(uint k=0;k<2;++k,r+=8)
        {
            float3 t=k==0?t0:t1;
            float3 ra=filtered(orderedCross(armA,t),slop),rb=filtered(orderedCross(armB,t),slop);
            float tv=inner(target,t);
            if(tgs?a.kinematic:!a.link) tv-=inner(ra,a.v.top)+inner(t,a.v.bottom);
            if(tgs?b.kinematic:!b.link) tv+=inner(rb,b.v.top)+inner(t,b.v.bottom);
            float2 resp=prepareResponse(a,b,t,ra,rb,scales,r);
            put(r,float4(ra,inner(error,t)*(tgs?1:p.invDt)));
            put(r+1,float4(rb,tv));
            put(r+2,float4(resp,0,0));
            scratch[r+3]=0;
        }
    }
    if(twist)
    {
        float3 ra=normal,rb=normal;
        float2 resp=prepareResponse(a,b,float3(0),ra,rb,scales,r);
        put(r,float4(ra,0));
        put(r+1,float4(rb,0));
        put(r+2,float4(resp,0,0));
        scratch[r+3]=0;
    }
}

uint lowerBound(uint id)
{
    uint lo=p.patches-p.patchCount,hi=p.patches;
    while(lo<hi)
    {
        uint mid=(lo+hi)/2;
        uint2 pair=source[manifold(mid)].xy;
        if(max(pair.x,pair.y)<id) lo=mid+1;
        else hi=mid;
    }
    return lo;
}

uint lowerTree(uint id)
{
    uint lo=p.firstPatch,hi=p.patches-p.patchCount;
    while(lo<hi)
    {
        uint mid=(lo+hi)/2;
        if(links[source[manifold(mid)].x-p.bodies].tree<id) lo=mid+1;
        else hi=mid;
    }
    return lo;
}

[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.rowSize;
    if(i>=(p.phase==43?p.links:p.patches)) return;
    uint status;
    InterlockedOr(scratch[0].x,0,status);
    if(status!=0) return;
    if(p.phase==43)
    {
        uint id=p.bodies+i;
        if(p.patchCount!=0) scratch[staticRange(i)]=uint4(lowerBound(id),lowerBound(id+1),0,0);
        if(i<p.trees && p.firstPatch<p.patches-p.patchCount)
            scratch[staticRange((p.patchCount!=0?p.links:0)+i)]=uint4(lowerTree(i),lowerTree(i+1),0,0);
        return;
    }
    uint m=manifold(i),c=cache(i);
    uint4 ids=source[m];
    uint first=source[m+2].x,n=source[m+1].w,anchors=source[c+8].x;
    if(ids.w==0x80000000u)
    {
        if(p.phase==30)
        {
            ids.w=0;
            if(p.substeps==0 || !validate(i,m,c,ids,first,0,0) || !validJoint(i,m,n)) fail(16384);
        }
        else prepareJoint(i,m,ids,n);
        return;
    }
    if(p.phase==30)
    {
        if(!validate(i,m,c,ids,first,n,(p.flags&2)!=0?0:anchors)) fail(16384);
    }
    else prepare(i,m,c,ids,first,n,anchors);
}
