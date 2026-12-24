// SPDX-License-Identifier: Apache-2.0
// One query per surface vertex. Packed escape links allow traversal
// without a bounded thread stack, dynamic allocation or global barriers.
struct Push
{
    uint vertices,tets,nodes,edges;
    uint pairs,row,capacity,flags;
    float distance,filterSq,tolerance;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> tree;
[[vk::binding(1,0)]] StructuredBuffer<uint4> boxes;
[[vk::binding(2,0)]] StructuredBuffer<uint> data;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> output;
void fail(uint code) { InterlockedOr(output[0].x,code); }
float3 vertex(uint id,uint base)
{
    uint i=base+4*id;
    return asfloat(uint3(data[i],data[i+1],data[i+2]));
}
#include "VolumeGeometry.slangh"
float distanceLimit()
{
    if(p.flags==0) return p.distance;
    return 2.f*asfloat(data[9*p.vertices+2*p.tets+2*p.pairs]);
}
bool filtered(uint v,uint tet)
{
    uint lo=0,hi=p.pairs;
    while(lo<hi)
    {
        uint mid=(lo+hi)/2;
        uint at=9*p.vertices+2*p.tets+2*mid;
        uint a=data[at],b=data[at+1];
        if(a==v && b==tet) return true;
        if(a<v || (a==v && b<tet)) lo=mid+1;
        else hi=mid;
    }
    return false;
}
struct Hit { float3 point,normal; float dist; uint id; };
void face(float3 x,float3 a,float3 b,float3 c,float3 opposite,inout Hit hit)
{
    float3 q=nearest(x,a,b,c);
    float r=sq(q-x);
    if(r<hit.dist)
    {
        float3 n=wedge(b-a,c-a);
        float m=sq(n);
        n=m>0?n*rsqrt(m):0;
        hit.normal=inner(n,opposite-a)>0?-n:n;
        hit.point=q;
        hit.dist=r;
    }
}
bool query(float3 x,uint4 ids,uint base,uint mask,out Hit hit)
{
    float3 a=vertex(ids.x,base),b=vertex(ids.y,base),c=vertex(ids.z,base),d=vertex(ids.w,base);
    float3 ab=b-a,ac=c-a,ad=d-a;
    float3 n0=wedge(ab,ac),n1=wedge(ac,ad),n2=wedge(ad,ab),n3=wedge(d-b,c-b);
    hit.point=hit.normal=0;
    hit.id=0;
    hit.dist=3.402823466e38f;
    if(base==0 && inner(ab,n1)<=1.e-9f) return false;
    if(!all(isfinite(a)) || !all(isfinite(b)) || !all(isfinite(c)) || !all(isfinite(d)))
    { fail(2); return false; }
    bool inside=inner(n0,x-a)*inner(n0,ad)>=0 && inner(n1,x-a)*inner(n1,ab)>=0 &&
                inner(n2,x-a)*inner(n2,ac)>=0 && inner(n3,x-b)*inner(n3,a-b)>=0;
    if((mask&1)!=0) face(x,a,b,c,d,hit);
    if((mask&2)!=0) face(x,a,b,d,c,hit);
    if((mask&4)!=0) face(x,a,c,d,b,hit);
    if((mask&8)!=0) face(x,b,c,d,a,hit);
    if(base!=0) return !inside && hit.dist>p.filterSq;
    float3 v=x-hit.point;
    float projection=inner(v,hit.normal);
    if(inside) hit.dist=projection;
    else
    {
        if(projection<=0) return false;
        hit.dist=sqrt(hit.dist);
        if(hit.dist>0) v*=inverseLength(hit.dist);
        if(inner(hit.normal,v)>.707f) hit.normal=v;
    }
    return hit.dist<distanceLimit();
}
void consider(uint v,float3 x,float3 rest,uint t,inout Hit best)
{
    uint4 ids=uint4(tree[4*t],tree[4*t+1],tree[4*t+2],tree[4*t+3]);
    uint mask=data[9*p.vertices+t]&15;
    if(mask==0 || any(ids==v) || filtered(v,t)) return;
    if(any(ids>=p.vertices)) { fail(1); return; }
    float stress=asfloat(data[9*p.vertices+p.tets+t]);
    if(!isfinite(stress)) { fail(2); return; }
    if(stress>p.tolerance) return;
    Hit selected,prior;
    if(!query(x,ids,0,mask,selected) || selected.dist>=best.dist) return;
    if(!query(rest,ids,4*p.vertices,15,prior)) return;
    selected.id=t;
    best=selected;
}
[numthreads(128,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    uint v=index.x+index.y*p.row;
    if(v>=p.vertices) return;
    uint outIndex=1+3*v;
    output[outIndex]=uint4(0xffffffffu);
    uint owner=data[8*p.vertices+v];
    if(owner==0xffffffffu || filtered(v,0xfffffu)) return;
    if(owner>=p.tets) { fail(1); return; }
    float3 x=vertex(v,0),rest=vertex(v,4*p.vertices);
    if(!all(isfinite(x)) || !all(isfinite(rest))) { fail(2); return; }
    uint heads=4*p.tets+p.nodes,slots=heads+2*p.nodes;
    uint edge=tree[heads];
    Hit best;
    best.id=0xffffffffu;
    best.dist=distanceLimit();
    if(!isfinite(best.dist) || best.dist<0) { fail(2); return; }
    best.normal=best.point=0;
    uint steps=0;
    while(edge!=0xffffffffu)
    {
        if(edge>=p.edges || ++steps>p.edges) { fail(1); return; }
        uint b=2*(p.nodes+edge);
        float3 lo=asfloat(boxes[b].xyz),hi=asfloat(boxes[b+1].xyz);
        uint desc=tree[slots+edge];
        edge=tree[slots+p.edges+edge];
        if(sq(clamp(x,lo,hi)-x)>=distanceLimit()*distanceLimit()) continue;
        if((desc&1)!=0)
        {
            uint start=desc>>7,count=(desc>>1)&63;
            if(start>=p.tets || count>p.tets-start) { fail(1); return; }
            for(uint j=0;j<count;++j) consider(v,x,rest,start+j,best);
        }
        else
        {
            uint child=desc>>11;
            if(child>=p.nodes) { fail(1); return; }
            edge=tree[heads+2*child];
        }
    }
    if(best.id!=0xffffffffu)
    {
        if(!all(isfinite(best.point)) || !all(isfinite(best.normal)) || !isfinite(best.dist)) { fail(2); return; }
        uint ticket;
        InterlockedAdd(output[0].y,1,ticket);
        if(ticket>=p.capacity) { fail(4); return; }
        output[outIndex]=uint4(owner,best.id,v,0);
        output[outIndex+1]=asuint(float4(best.point,0));
        output[outIndex+2]=asuint(float4(best.normal,best.dist));
    }
}
