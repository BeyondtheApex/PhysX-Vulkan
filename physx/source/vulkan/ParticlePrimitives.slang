// SPDX-License-Identifier: Apache-2.0
struct Push
{
    uint stage,width,n,live,count,limit,tiles,base;
    float contact,rest,scale;
    uint diffuse;
    float offset,invRadius,spiky1,ceiling;
};
struct Shape { float4 center,rotation,dimensions; uint4 id; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> state;
[[vk::binding(1,0)]] StructuredBuffer<Shape> shapes;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> status;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> dst;
groupshared uint scan[128];
static const uint INVALID=0x01000000u,OVERFLOW=0x02000000u;
void fail(uint bits) { uint old; InterlockedOr(dst[0],bits,old); }

float3 readPosition(uint i)
{
    uint j=4*i;
    return asfloat(uint3(state[j],state[j+1],state[j+2]));
}
float inner(float3 a,float3 b)
{
    precise float y=a.y*b.y;
    return fma(a.z,b.z,fma(a.x,b.x,y));
}
float lengthSq(float3 a) { return inner(a,a); }
float3 rotatePoint(float4 q,float3 v,bool inverse)
{
    float3 u=2.0f*v;
    float3 t=fma(q.yzx,u.zxy,-q.zxy*u.yzx);
    float w2=fma(q.w,q.w,-0.5f);
    precise float3 crossTerm=t*(inverse?-q.w:q.w);
    return fma(q.xyz,inner(q.xyz,u).xxx,fma(u,w2.xxx,crossTerm));
}
float3 axisX(float4 q)
{
    float w=2.0f*q.w,x=2.0f*q.x;
    return fma(q.xyz,x.xxx,float3(fma(q.w,w,-1.0f),q.z*w,-q.y*w));
}
bool query(Shape s,float3 point,float radius,bool test,out float4 plane)
{
    plane=0.0f;
    float3 d=point-s.center.xyz;
    float3 a=s.dimensions.xyz;
    float4 q=s.rotation;
    if(s.id.x==1)
    {
        float3 normal=axisX(q);
        float dist=inner(normal,point)-inner(normal,s.center.xyz);
        plane=float4(normal,dist);
        return !test || dist<=radius;
    }
    if(s.id.x==3)
    {
        float3 local=rotatePoint(q,d,true);
        float3 clamped=clamp(local,-a,a);
        float3 gap=local-clamped;
        float sq=lengthSq(gap);
        if(test && sq>radius*radius) return false;
        float3 left=a-abs(local);
        float3 normal;
        float dist;
        if(all(left>=0.0f))
        {
            // PhysX breaks ties in x, y, z order. Zero points outward.
            uint k=left.x<=left.y && left.x<=left.z?0:(left.y<=left.z?1:2);
            normal=0.0f;
            normal[k]=local[k]>=0.0f?1.0f:-1.0f;
            dist=-left[k];
        }
        else
        {
            dist=sqrt(sq);
            normal=gap*rsqrt(sq);
        }
        plane=float4(rotatePoint(q,normal,false),dist);
        return true;
    }
    float r=a.x;
    float sq;
    if(s.id.x==2)
    {
        precise float3 dir=axisX(q);
        dir.y=fma(q.z,2.0f*q.w,q.y*(2.0f*q.x));
        precise float3 h=dir*a.x;
        precise float3 ap=d+h,ab=h+h;
        float denom=lengthSq(ab);
        precise float t=denom>0.0f?saturate(inner(ap,ab)*(1.0f/denom)):0.0f;
        sq=lengthSq(fma(-ab,t.xxx,ap));
        d=fma(-h,(2.0f*t-1.0f).xxx,d);
        r=a.y;
    }
    else sq=lengthSq(d);
    if(test && sq>(r+radius)*(r+radius)) return false;
    float dist=sqrt(sq);
    precise float inv=1.0f/max(dist,1.192092896e-7f);
    float3 normal=dist>1.192092896e-7f?d*inv:float3(1,0,0);
    plane=float4(normal,dist-r);
    return true;
}
uint tileStart() { return 5+p.live; }
uint addCapped(uint a,uint b) { return min(a+b,p.limit+1); }
uint prefix(uint lane,uint v)
{
    scan[lane]=v;
    GroupMemoryBarrierWithGroupSync();
    for(uint step=1;step<128;step*=2)
    {
        uint add=lane>=step?scan[lane-step]:0;
        GroupMemoryBarrierWithGroupSync();
        scan[lane]=addCapped(scan[lane],add);
        GroupMemoryBarrierWithGroupSync();
    }
    return lane==0?0:scan[lane-1];
}
void offsets(uint lane)
{
    uint chunk=(p.tiles+127)/128;
    uint begin=chunk*lane,end=min(begin+chunk,p.tiles),sum=0;
    for(uint j=begin;j<end;++j) sum=addCapped(sum,dst[tileStart()+j]);
    uint base=prefix(lane,sum);
    if(lane==127)
    {
        dst[1]=dst[4+p.live]=scan[lane];
        if(scan[lane]>p.limit) fail(OVERFLOW);
    }
    for(uint j=begin;j<end;++j)
    {
        uint count=dst[tileStart()+j];
        dst[tileStart()+j]=base;
        base=addCapped(base,count);
    }
}
uint generate(uint i,uint first,uint end,bool write)
{
    float3 origin=readPosition(2*p.n+i);
    precise float3 offset=(readPosition(i)-origin)*p.scale;
    float3 center=origin+offset;
    float sweep=sqrt(lengthSq(offset));
    if(!all(isfinite(center)) || !isfinite(sweep)) { fail(INVALID); return 0; }
    uint count=0;
    for(uint k=0;k<p.count;++k)
    {
        Shape s=shapes[k];
        float radius=sweep+(p.contact+s.center.w);
        float4 hit;
        if(!isfinite(radius)) { fail(INVALID); continue; }
        if(!query(s,center,radius,true,hit)) continue;
        if(p.scale!=0.0f) query(s,origin,0.0f,false,hit);
        hit.w-=p.rest+s.dimensions.w;
        if(!all(isfinite(hit))) { fail(INVALID); continue; }
        if(write)
        {
            if(first+count>=end) { fail(OVERFLOW); break; }
            uint j=p.base+8*(first+count);
            for(uint l=0;l<4;++l) dst[j+l]=asuint(hit[l]);
            dst[j+4]=i; dst[j+5]=s.id.y; dst[j+6]=s.id.z; dst[j+7]=s.id.w;
        }
        ++count;
    }
    return count;
}
[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint tile=group.x+group.y*p.width;
    uint i=128*tile+lane;
    if(p.stage==5)
    {
        if(i==0) { uint old; InterlockedOr(status[0],dst[0],old); }
        return;
    }
    if(status[0]!=0) return;
    if(p.stage==0)
    {
        if(i>=p.count) return;
        Shape s=shapes[i];
        float4 a=s.dimensions,q=s.rotation;
        if(s.id.x>3 || !all(isfinite(s.center)) || !all(isfinite(q)) || !all(isfinite(a)) ||
           abs(dot(q,q)-1.0f)>0.00201f || s.center.w<0.0f || !isfinite(p.rest+a.w) ||
           (s.id.x==0 && a.x<=0.0f) || (s.id.x==2 && (a.x<0.0f || a.y<=0.0f)) ||
           (s.id.x==3 && any(a.xyz<=0.0f))) fail(INVALID);
        return;
    }
    if(p.stage==2) { offsets(lane); return; }
    if(tile>=p.tiles) return;
    if(p.stage==1)
    {
        uint count=0;
        if(i<p.live) count=generate(i,0,0,false);
        if(p.diffuse!=0 && count>12) fail(OVERFLOW);
        uint rank=prefix(lane,count);
        if(i<p.live) dst[4+i]=rank;
        if(lane==127) dst[tileStart()+tile]=scan[lane];
        return;
    }
    if(dst[1]>p.limit) return;
    if(p.stage==3)
    {
        // Keep the previous scan's row boundaries immutable while scattering.
        // A driver that contracts the two geometry evaluations differently
        // must never overrun a row, or leave an unwritten contact in it.
        uint first=dst[1];
        if(i<p.live) first=dst[4+i]+dst[tileStart()+tile];
        scan[lane]=first;
        GroupMemoryBarrierWithGroupSync();
        if(i>=p.live) return;
        uint end=dst[1];
        if(lane<127) end=scan[lane+1];
        else if(tile+1<p.tiles) end=dst[tileStart()+tile+1];
        dst[4+i]=first;
        if(first>end || end>dst[1]) { fail(INVALID); return; }
        if(first<end)
        {
            if(generate(i,first,end,true)!=end-first) fail(INVALID);
        }
        return;
    }
    if(i>=p.live) return;
    uint begin=dst[4+i],end=dst[5+i];
    if(begin>=end) return;
    if(p.stage==6)
    {
        // Rebound state is the density bank. Earlier shape passes may
        // already have contributed to this sorted particle.
        float rho=asfloat(state[p.n+i]);
        if(!isfinite(rho)) { fail(INVALID); return; }
        for(uint k=begin;k<end;++k)
        {
            float dist=max(0.0f,asfloat(dst[p.base+8*k+3])+p.offset);
            float w=fma(-dist,p.invRadius,1.0f);
            rho=fma(p.spiky1,w*w,rho);
        }
        if(!isfinite(rho)) { fail(INVALID); return; }
        state[p.n+i]=asuint(min(rho,p.ceiling));
        return;
    }
    if(end-begin>12) { fail(OVERFLOW); return; }
    float3 pos=readPosition(i);
    for(uint k=begin;k<end;++k)
    {
        uint j=p.base+8*k;
        float3 n=asfloat(uint3(dst[j],dst[j+1],dst[j+2]));
        pos=fma(-n,asfloat(dst[j+3]).xxx,pos);
    }
    if(all(isfinite(pos)))
    {
        for(uint k=0;k<3;++k) state[4*i+k]=asuint(pos[k]);
    }
    else fail(INVALID);
}
