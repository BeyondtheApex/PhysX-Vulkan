// SPDX-License-Identifier: Apache-2.0
struct Push
{
    uint stage,width,n,live,count,limit,tiles,base;
    float contact,rest,scale;
    uint diffuse; // 0 primary, 1 strict diffuse stream, 2 scene diffuse projection
    float offset,invRadius,spiky1,ceiling;
    uint hulls,topology,meshes,records;
    uint fields,slots,atlasWords,scene;
};
struct Shape { float4 center,rotation,dimensions; uint4 id; uint passBase; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> state;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> packet;
#ifdef PX_PARTICLE_MESH
[[vk::binding(2,0)]] StructuredBuffer<uint4> geometry;
#elif defined(PX_PARTICLE_SDF)
[[vk::binding(2,0)]] StructuredBuffer<uint> atlas;
#else
[[vk::binding(2,0)]] RWStructuredBuffer<uint> status;
#endif
[[vk::binding(3,0)]] RWStructuredBuffer<uint> dst;
groupshared uint scan[128];
// Match the order of the five rigid-particle GPU buckets. Only the scene
// diffuse stream repurposes the link word. Its contacts never feed back.
static const uint HULL_PASS=0,PRIMITIVE_PASS=1,MESH_PASS=2,SDF_PASS=3,HEIGHT_PASS=4;
static const uint SCENE_DIFFUSE=2;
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
// Shape packet, per-instance scale orientation and topology offset,
// mesh-space ConvexHulls records, then transformed vertices and planes.
// The latter are relative to the instance origin to retain local precision.
Shape readShape(uint index)
{
    uint a=4*index;
    Shape s;
    s.center=asfloat(packet[a]);
    s.rotation=asfloat(packet[a+1]);
    s.dimensions=asfloat(packet[a+2]);
    s.id=packet[a+3];
    // CUDA processes existing pairs first, then new pairs in the same
    // bucket order. Direct low-level packets carry plain geometry tags.
    s.passBase=0;
    if(p.scene!=0)
    {
        s.passBase=(s.id.x>>31)*(HEIGHT_PASS+1);
        s.id.x&=0x7fffffffu;
    }
    return s;
}
uint instanceBase(uint h) { return 4*p.count+2*h; }
static const uint SDF_MESH=0x200u;
uint fieldScratch(uint i) { return p.base+8*p.limit+2*i; }
uint topologyBase() { return instanceBase(p.hulls+p.meshes+p.fields); }
uint rangesBase() { return topologyBase()+p.topology; }
uint gridInfo() { return rangesBase()+2*(1+p.count); }
uint features(uint h) { return (p.scene!=0?gridInfo()+1:rangesBase())+128*h; }
// CUDA enumerates min(span,size) consecutive cells starting at lo.
// A non-power-of-two dimension masks away internal bits. Find the first
// cell >= lo with the requested masked hash, including unsigned wrap.
bool containsCell(uint lo,uint span,uint size,uint cell)
{
    uint mask=size-1;
    if((mask&size)==0) return ((cell-lo)&mask)<span;
    uint target=cell&mask,difference=(target^lo)&mask;
    if(difference==0) return true;
    uint bit=1u<<firstbithigh(difference);
    if((bit&target)==0)
    {
        // Carry into the lowest free zero above the differing bit.
        uint freeBits=~(mask|lo|(bit-1));
        bit=freeBits&(0u-freeBits);
    }
    uint low=bit-1;
    uint candidate=(lo&~low)|bit|(target&low);
    return candidate-lo<span;
}
bool overlap(uint k,float contact,float3 prediction)
{
    uint a=rangesBase(),b=a+2*(k+1);
    float3 lo=max(asfloat(packet[a].xyz),asfloat(packet[b].xyz));
    float3 hi=min(asfloat(packet[a+1].xyz),asfloat(packet[b+1].xyz));
    if(any(lo>hi)) return false;
    // Test the predicted cell, even though non-speculative contact
    // geometry uses the original point. BV32 and SDF do not use this grid.
    float width=asfloat(packet[a].w);
    uint3 dims=packet[gridInfo()].xyz;
    float3 begin=floor((lo-contact)/width),last=floor((hi+contact)/width);
    if(any(begin< -2147483648.f) || any(last>=2147483648.f)) return true;
    uint3 first=uint3(int3(begin)),extent=uint3(int3(last))-first;
    uint3 cell=uint3(int3(floor(prediction/width)));
    uint3 span=min(extent,dims-1)+1;
    return containsCell(first.x,span.x,dims.x,cell.x) &&
           containsCell(first.y,span.y,dims.y,cell.y) &&
           containsCell(first.z,span.z,dims.z,cell.z);
}
float3 scaledDirection(float3 v,float4 rotation,float3 scale)
{
    return rotatePoint(rotation,rotatePoint(rotation,v,false)*scale,true);
}
void transformHull(uint h,uint lane)
{
    if(h>=p.hulls) return;
    uint4 info=packet[instanceBase(h)+1];
    float4 q=asfloat(packet[instanceBase(h)]);
    if(info.x>=p.count || info.y>=p.topology || !all(isfinite(q)) ||
       abs(dot(q,q)-1.f)>.00201f || info.w!=0) { fail(INVALID); return; }
    Shape s=readShape(info.x);
    if(s.id.x!=5 || s.id.w!=h || any(s.dimensions.xyz<=0)) { fail(INVALID); return; }
    uint base=topologyBase()+info.y;
    uint4 meta=packet[base];
    uint nv=meta.x,nf=meta.y,ne=meta.z;
    if(nv<4 || nf<4 || nv>64 || nf>64 || ne!=nv+nf-2 || meta.w!=2*ne ||
       3+nv+2*nf+ne+(meta.w+3)/4>p.topology-info.y) { fail(INVALID); return; }
    if(lane<ne)
    {
        uint4 edge=packet[base+3+nv+2*nf+lane];
        if(any(edge.xy>=nf) || any(edge.zw>=nv) || edge.z==edge.w) fail(INVALID);
    }
    float4 value;
    if(lane<nv)
    {
        float3 v=asfloat(packet[base+3+lane].xyz);
        v=scaledDirection(v,q,s.dimensions.xyz);
        value=float4(rotatePoint(s.rotation,v,false),0);
    }
    else if(lane>=64 && lane-64<nf)
    {
        float4 plane=asfloat(packet[base+3+nv+(lane-64)]);
        // A plane normal transforms by the inverse transpose. The signed
        // offset must be divided by the same length as the normal.
        float3 n=scaledDirection(plane.xyz,q,1.f/s.dimensions.xyz);
        n=rotatePoint(s.rotation,n,false);
        float len=lengthSq(n);
        if(!(len>0.f) || !isfinite(len)) { fail(INVALID); return; }
        value=float4(n,plane.w)*rsqrt(len);
    }
    else return;
    if(!all(isfinite(value))) { fail(INVALID); return; }
    packet[features(h)+lane]=asuint(value);
}
float signedDistance(float4 plane,float3 x)
{
    return inner(plane.xyz,x)+plane.w;
}
bool convexPoint(uint h,float3 x,float radius,bool test,out float4 hit)
{
    hit=0;
    uint base=topologyBase()+packet[instanceBase(h)+1].y;
    uint4 meta=packet[base];
    uint data=features(h),planes=data+64;
    float4 nearest=asfloat(packet[planes]);
    float separation=signedDistance(nearest,x);
    // Any separating half-space suffices to reject the swept sphere.
    // A speculative re-query must still find the actual closest feature.
    if(test && separation>radius) return false;
    uint face=0;
    for(uint i=1;i<meta.y;++i)
    {
        float4 plane=asfloat(packet[planes+i]);
        float d=signedDistance(plane,x);
        if(test && d>radius) return false;
        if(d>separation){ separation=d; nearest=plane; face=i; }
    }
    hit=float4(nearest.xyz,separation);
    if(separation<=0.f) return true;
    // For an exterior point the largest plane separation is a lower
    // bound. It is exact only when the projected point lies on the face.
    float3 projection=fma(-nearest.xyz,separation.xxx,x);
    bool onFace=true;
    for(uint j=0;j<meta.y;++j)
    {
        if(j!=face && signedDistance(asfloat(packet[planes+j]),projection)>0.f)
        { onFace=false; break; }
    }
    if(onFace) return true;
    // The closest feature is an edge or a vertex. Test each cooked edge
    // once, clamping the segment parameter to include both endpoints.
    uint edges=base+3+meta.x+2*meta.y;
    float3 gap=0;
    float best=3.402823466e+38f;
    for(uint k=0;k<meta.z;++k)
    {
        uint2 ends=packet[edges+k].zw;
        float3 a=asfloat(packet[data+ends.x].xyz),b=asfloat(packet[data+ends.y].xyz);
        float3 ab=b-a,ap=x-a;
        float denom=lengthSq(ab);
        float t=denom>0.f?saturate(inner(ap,ab)/denom):0.f;
        precise float3 delta=fma(-ab,t.xxx,ap);
        float sq=lengthSq(delta);
        if(sq<best){ best=sq; gap=delta; }
    }
    if(test && best>radius*radius) return false;
    if(best>0.f) hit=float4(gap*rsqrt(best),sqrt(best));
    return true;
}
#ifdef PX_PARTICLE_CORES
#include "ParticleCores.slangh"
#else
bool validCore(uint type,float3 a) { return false; }
#endif
bool query(Shape s,float3 point,float radius,bool test,out float4 plane)
{
    plane=0.0f;
    float3 d=point-s.center.xyz;
    if(s.id.x==5) return convexPoint(s.id.w,d,radius,test,plane);
    float3 a=s.dimensions.xyz;
    float4 q=s.rotation;
#ifdef PX_PARTICLE_CORES
    if(s.id.x>=CORE)
    {
        // Conservative world-space rejection before any support search.
        // Allow for the SDK quaternion norm tolerance and the rounding of
        // world support points. Never cull the original-position CCD query.
        float reach=(a.x+a.y+a.z)*1.01f+radius;
        if(test && any(abs(d)>reach+abs(s.center.xyz)*4.7683716e-7f)) return false;
        plane=coreContact(s.id.x-CORE,point,s.center.xyz,q,a);
        if(!all(isfinite(plane))) { fail(INVALID); return false; }
        return !test || plane.w<=radius;
    }
#endif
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
#ifdef PX_PARTICLE_MESH
#include "ParticleTriangles.slangh"
#endif
uint generate(uint i,uint first,uint end,bool write)
{
    float3 origin=readPosition(2*p.n+i);
    precise float3 offset=(readPosition(i)-origin)*p.scale;
    float3 center=origin+offset;
    float sweep=sqrt(lengthSq(offset));
    if(!all(isfinite(center)) || !isfinite(sweep)) { fail(INVALID); return 0; }
    uint count=0;
    uint oneWay=0;
    for(uint k=0;k<p.count && p.count!=p.fields;++k)
    {
        Shape s=readShape(k);
        if(s.id.x==SDF_MESH) continue;
#ifdef PX_PARTICLE_MESH
        if(write && p.fields!=0 && s.id.x==9) continue;
#endif
        float radius=sweep+(p.contact+s.center.w);
        float4 hit;
        if(!isfinite(radius)) { fail(INVALID); continue; }
#ifdef PX_PARTICLE_MESH
        if(s.id.x==8 || s.id.x==9)
        {
            count+=surfaceContacts(s,i,origin,center,radius,first+count,end,write,oneWay);
            continue;
        }
#endif
        bool found=false;
        [loop] for(uint step=0;step<2;++step)
        {
            found=query(s,step==0?center:origin,radius,step==0,hit);
            if(!found || !write || p.scale==0.f) break;
        }
        if(!found) continue;
        if(p.scene!=0 && !overlap(k,p.contact+s.center.w,readPosition(i))) continue;
#ifdef PX_PARTICLE_CORES
        // Live state fits a Vulkan storage range (48 bytes per particle).
        // Use the high bit only between scatter and depth refinement.
        bool pending=hit.w<0.f && s.id.x>=CORE+3;
#endif
        hit.w-=p.rest+s.dimensions.w;
        if(!all(isfinite(hit))) { fail(INVALID); continue; }
        if(write)
        {
            if(first+count>=end) { fail(OVERFLOW); break; }
            uint j=p.base+8*(first+count);
            for(uint l=0;l<4;++l) dst[j+l]=asuint(hit[l]);
            uint tag=s.id.w;
            if(s.id.x==5) tag=packet[instanceBase(s.id.w)+1].z;
            if(p.diffuse==SCENE_DIFFUSE) tag=s.passBase+(s.id.x==5?HULL_PASS:PRIMITIVE_PASS);
            dst[j+4]=i; dst[j+5]=s.id.y; dst[j+6]=s.id.z; dst[j+7]=tag;
#ifdef PX_PARTICLE_CORES
            if(pending) { dst[j+4]=i|DEPTH_BIT; dst[j+5]=k; }
#endif
        }
        ++count;
    }
    // The atlas and BV32 passes share binding 2. Reserve a contiguous
    // interval after triangles, before height fields. Carry the static
    // contact budget across dispatches in the high nibble of each word.
    if(p.fields!=0)
    {
        uint temp=fieldScratch(i),packed=dst[temp],n=packed&0x0fffffffu;
        if(write)
        {
            if(first+count>end || n>end-(first+count)) { fail(OVERFLOW); return 0; }
            dst[temp+1]=(first+count)|(oneWay<<28);
            oneWay=min(12u,oneWay+(packed>>28));
        }
        count+=n;
#ifdef PX_PARTICLE_MESH
        if(write) for(uint h=0;h<p.meshes;++h)
        {
            uint idx=packet[instanceBase(p.hulls+h)+1].x;
            if(idx>=p.count) { fail(INVALID); return 0; }
            Shape s=readShape(idx);
            if(s.id.x==9)
                count+=surfaceContacts(s,i,origin,center,sweep+(p.contact+s.center.w),first+count,end,true,oneWay);
        }
#endif
    }
    return count;
}
#if !defined(PX_CORE_DEPTH) && !defined(PX_PARTICLE_SDF)
[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint tile=group.x+group.y*p.width;
    uint i=128*tile+lane;
#ifdef PX_PARTICLE_MESH
    if(dst[2]!=0) return;
#else
    if(p.stage==5)
    {
        if(i==0)
        {
            uint old;
            InterlockedOr(status[0],dst[0],old);
            if(p.meshes!=0 || p.fields!=0) dst[2]=old|dst[0];
        }
        return;
    }
    if(status[0]!=0) return;
    if(p.stage==7) { transformHull(tile,lane); return; }
    if(p.stage==0)
    {
        if(i>=p.count) return;
        Shape s=readShape(i);
        if(s.id.x==5)
        {
            if(s.id.w>=p.hulls) { fail(INVALID); return; }
            if(packet[instanceBase(s.id.w)+1].x!=i) fail(INVALID);
        }
        if(s.id.x==8 || s.id.x==9)
        {
            if(s.id.w>=p.meshes) { fail(INVALID); return; }
            uint inst=instanceBase(p.hulls+s.id.w);
            float4 r=asfloat(packet[inst]);
            uint4 info=packet[inst+1];
            if((s.id.x==9 && any(s.dimensions.xyz<=0)) || info.x!=i || info.y>=p.records || info.w!=0 || any(s.dimensions.xyz==0.f) ||
               !all(isfinite(r)) || abs(dot(r,r)-1.f)>.00201f) fail(INVALID);
        }
        if(s.id.x==SDF_MESH)
        {
            if(s.id.w>=p.fields) { fail(INVALID); return; }
            uint inst=instanceBase(p.hulls+p.meshes+s.id.w);
            float4 r=asfloat(packet[inst]);
            uint4 info=packet[inst+1];
            if(info.x!=i || info.y>=p.slots || info.w!=0 || any(s.dimensions.xyz==0.f) ||
               !all(isfinite(r)) || abs(dot(r,r)-1.f)>.00201f) fail(INVALID);
        }
        float4 a=s.dimensions,q=s.rotation;
        if((s.id.x>3 && s.id.x!=5 && s.id.x!=8 && s.id.x!=9 && s.id.x!=SDF_MESH && !validCore(s.id.x,a.xyz)) || !all(isfinite(s.center)) || !all(isfinite(q)) || !all(isfinite(a)) ||
           abs(dot(q,q)-1.0f)>0.00201f || s.center.w<0.0f || !isfinite(p.rest+a.w) ||
           (s.id.x==0 && a.x<=0.0f) || (s.id.x==2 && (a.x<0.0f || a.y<=0.0f)) ||
           (s.id.x==3 && any(a.xyz<=0.0f))) fail(INVALID);
        return;
    }
    if(p.stage==2) { offsets(lane); return; }
#endif
    if(tile>=p.tiles) return;
    if(p.stage==1)
    {
        uint count=0;
        if(i<p.live) count=generate(i,0,0,false);
        if(p.diffuse==1 && count>12) fail(OVERFLOW);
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
        // CUDA initializes static density from one-way terrain rows
        // before it accumulates ordinary rigid contacts. Rounding can
        // otherwise depend on the order in which actors were inserted.
        bool split=p.scene!=0 && (p.meshes!=0 || p.fields!=0) && end-begin>1;
        [loop] for(uint pass=0;pass<(split?2:1);++pass)
        {
            for(uint k=begin;k<end;++k)
            {
                uint row=p.base+8*k;
                if(split && ((dst[row+7]==0xfffffffeu)!=(pass==0))) continue;
                float dist=max(0.0f,asfloat(dst[row+3])+p.offset);
                float w=fma(-dist,p.invRadius,1.0f);
                rho=fma(p.spiky1,w*w,rho);
            }
        }
        if(!isfinite(rho)) { fail(INVALID); return; }
        state[p.n+i]=asuint(min(rho,p.ceiling));
        return;
    }
    // Keep every row and all capacity checks. Only the public diffuse
    // projection has CUDA's per-particle cap. Break ties in packet order.
    bool limited=end-begin>12;
    if(limited)
    {
        if(p.diffuse!=SCENE_DIFFUSE) { fail(OVERFLOW); return; }
        uint old;
        InterlockedAdd(dst[3],end-begin-12,old);
    }
    float3 pos=readPosition(i);
    bool ordered=p.diffuse==SCENE_DIFFUSE && end-begin>1;
    uint buckets=0;
    if(ordered)
    {
        for(uint k=begin;k<end;++k) buckets|=1u<<dst[p.base+8*k+7];
    }
    else buckets=1;
    uint used=0;
    [loop] while(buckets!=0 && used<12)
    {
        uint bucket=firstbitlow(buckets);
        buckets&=buckets-1;
        for(uint k=begin;k<end && used<12;++k)
        {
            uint j=p.base+8*k;
            if(ordered && dst[j+7]!=bucket) continue;
            float3 n=asfloat(uint3(dst[j],dst[j+1],dst[j+2]));
            pos=fma(-n,asfloat(dst[j+3]).xxx,pos);
            ++used;
        }
    }
    if(used!=min(12u,end-begin)) { fail(INVALID); return; }
    if(all(isfinite(pos)))
    {
        for(uint k=0;k<3;++k) state[4*i+k]=asuint(pos[k]);
    }
    else fail(INVALID);
}
#endif
