// SPDX-License-Identifier: Apache-2.0
// Prepare one contact manifold per invocation. All storage offsets are uint4
// indices. The output is consumed directly by TgsContacts without a readback.
struct Params {
    uint bodies, patches, points, indices;
    uint previousBase, previousCount, currentBase, stage;
    float step, invStep, dt, invDt;
    float bounce, offset, correlation, bias;
    uint rowSize;
    uint forceCount, reportCount, reportBase, claimBase;
    uint entries, routeBase, width, pgs;
    float ccdMaxSeparation;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> source;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> cache;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> stream;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;

struct Body {
    float3 pos;
    float4 q, lin, ang;
    float3 ix, iy, iz;
    float limit, slop;
    bool kinematic;
};
Body body(uint i)
{
    uint k=8*i;
    Body b;
    b.pos=asfloat(source[k].xyz);
    b.q=asfloat(source[k+1]);
    b.lin=asfloat(source[k+2]);
    b.ang=asfloat(source[k+3]);
    b.ix=asfloat(source[k+4].xyz);
    b.iy=asfloat(source[k+5].xyz);
    b.iz=asfloat(source[k+6].xyz);
    b.limit=asfloat(source[k+7].x);
    b.slop=asfloat(source[k+7].y);
    b.kinematic=source[k+7].z!=0;
    return b;
}
float inner(float3 x,float3 y)
{
    return mad(x.z,y.z,mad(x.x,y.x,x.y*y.y));
}
float3 rotate(float4 q,float3 v)
{
    v*=2.0;
    return mad(q.xyz,inner(q.xyz,v),mad(v,mad(q.w,q.w,-0.5),cross(q.xyz,v)*q.w));
}
float3 inverseRotate(float4 q,float3 v) { return rotate(float4(-q.xyz,q.w),v); }
float3 inertia(Body b,float3 v)
{
    return mad(b.iz,float3(v.z),mad(b.ix,float3(v.x),b.iy*v.y));
}
float3 filterSlop(float3 x,float threshold)
{
    return float3(abs(x.x)<threshold ? 0.0 : x.x,abs(x.y)<threshold ? 0.0 : x.y,abs(x.z)<threshold ? 0.0 : x.z);
}
uint pointBase() { return p.bodies*8+p.entries*7; }
float4 pointAt(uint i) { return asfloat(source[pointBase()+2*i]); }
float4 targetAt(uint i) { return asfloat(source[pointBase()+2*i+1]); }
uint historyIndex(uint i) { return source[pointBase()+p.points*2+i/4][i%4]; }

struct Anchors {
    float3 nA,nB;
    float3 a0,a1,b0,b1;
    uint count,id0,id1;
};
bool closeAnchor(float3 a,float3 b,float4 relQ,float3 relP,float3 normal)
{
    return abs(inner(a-(rotate(relQ,b)+relP),normal))<p.correlation;
}
Anchors correlate(Body a,Body b,float3 normal,uint4 span,uint count,uint flags,float threshold)
{
    Anchors f=(Anchors)0;
    f.id0=f.id1=255;
    if(count==0) return f;
    f.nA=inverseRotate(a.q,normal);
    f.nB=inverseRotate(b.q,normal);
    if((flags&8u)!=0) return f;
    if((flags&4u)==0 && span.z!=0) {
        // Relative transform from B to A, as in PxAlignedTransform::transformInv.
        float3 relP=inverseRotate(a.q,b.pos-a.pos);
        float4 relQ=float4(a.q.w*b.q.xyz-b.q.w*a.q.xyz-cross(a.q.xyz,b.q.xyz),
                           a.q.w*b.q.w+inner(a.q.xyz,b.q.xyz));
        for(uint j=0;j<span.z;++j) {
            uint old=(p.previousBase+historyIndex(span.y+j))*10;
            uint4 meta=cache[old+8];
            if(meta.y!=0 || meta.x==0 || meta.x>count) continue;
            float3 na=asfloat(cache[old].xyz),nb=asfloat(cache[old+1].xyz);
            if(inner(na,f.nA)<=0.999 || inner(na,rotate(relQ,nb))<=0.999) continue;
            float3 a0=asfloat(cache[old+2].xyz),b0=asfloat(cache[old+4].xyz);
            float3 a1=asfloat(cache[old+3].xyz),b1=asfloat(cache[old+5].xyz);
            if(!closeAnchor(a0,b0,relQ,relP,na)) continue;
            if(meta.x==2 && !closeAnchor(a1,b1,relQ,relP,na)) continue;
            f.nA=na; f.nB=nb; f.count=meta.x;
            f.a0=a0; f.b0=b0; f.a1=a1; f.b1=b1;
            break;
        }
    }
    if(f.count==2) {
        float3 lo=pointAt(span.x).xyz,hi=lo;
        for(uint j=1;j<count;++j) {
            float3 pt=pointAt(span.x+j).xyz;
            lo=min(lo,pt); hi=max(hi,pt);
        }
        if(4.0*inner(f.a0-f.a1,f.a0-f.a1)>=inner(hi-lo,hi-lo)) return f;
        f.count=0;
    }
    bool retained=f.count==1;
    float3 w0=retained ? rotate(a.q,f.a0)+a.pos : float3(0);
    float3 w1=0;
    float extent=0;
    uint id0=255,id1=255;
    for(uint j=0;j<count;++j) {
        float4 pt=pointAt(span.x+j);
        if(pt.w>=threshold) continue;
        float d0=inner(pt.xyz-w0,pt.xyz-w0);
        if(f.count==0) { w0=pt.xyz; id0=j; f.count=1; }
        else if(f.count==1) {
            extent=d0;
            if(d0>1.0e-8) { w1=pt.xyz; id1=j; f.count=2; }
        } else {
            float d1=inner(pt.xyz-w1,pt.xyz-w1);
            if(d0>d1) {
                if(d0>extent) { w1=pt.xyz; id1=j; extent=d0; }
            } else if(d1>extent) { w0=pt.xyz; id0=j; extent=d1; }
        }
    }
    if(f.count==2) {
        f.a1=inverseRotate(a.q,w1-a.pos);
        f.b1=inverseRotate(b.q,w1-b.pos);
        f.id1=id1;
    }
    if(f.count!=0 && !retained) {
        f.a0=inverseRotate(a.q,w0-a.pos);
        f.b0=inverseRotate(b.q,w0-b.pos);
        f.id0=id0;
    }
    return f;
}

void claim(uint key)
{
    uint bit=1u<<(key%32),old;
    InterlockedOr(status[p.claimBase+key/32],bit,old);
    if((old&bit)!=0) InterlockedOr(status[0],512u);
}
void prepareHeader(uint m,uint h,uint c,uint route,bool invalidFrame)
{
    for(uint j=0;j<8;++j) stream[h+j]=0;
    stream[h].x=0xffffffffu;
    if(!invalidFrame) for(uint j=0;j<10;++j) cache[c+j]=0;
    if(m==0) return;
    uint4 ids=source[m],routing=source[m+1],span=source[m+2];
    if(ids.x==0xffffffffu) return;
    if(p.width!=0) {
        if(ids.z!=0xffffffffu) ids.z/=p.width;
        routing.xy=uint2(status[route+1],status[route+2]);
    }
    uint count=routing.w;
    if((ids.w&0x80000000u)!=0) {
        // Express the basis and rows in the same 64-byte units as contact rows.
        if(count>20) {
            InterlockedOr(status[0],131072u);
            return;
        }
        stream[h]=ids;
        stream[h+1]=uint4(routing.xyz,2+(3*count+1)/2);
        stream[h+2]=uint4(0,count,span.w,0);
        return;
    }
    if(ids.x>=p.bodies || ids.y>=p.bodies || count>255 || span.x>p.points || count>p.points-span.x ||
       ((ids.w&2u)!=0 && (ids.w&4u)==0)) {
        InterlockedOr(status[0],64u);
        return;
    }
    if(span.y>p.indices || span.z>p.indices-span.y || span.z>255) {
        InterlockedOr(status[0],128u);
        return;
    }
    uint start=source[m+6].z;
    if(count>0 && start!=0xffffffffu) {
        if(start>p.forceCount || count>p.forceCount-start) InterlockedOr(status[0],256u);
        else for(uint j=0;j<count;++j) claim(start+j);
    }
    if(span.w!=0xffffffffu) {
        if(span.w>=p.reportCount) InterlockedOr(status[0],256u);
        else claim(p.forceCount+span.w);
    }
    for(uint j=0;j<span.z;++j) {
        uint candidate=historyIndex(span.y+j);
        if(candidate>=p.previousCount) { InterlockedOr(status[0],128u); return; }
        uint4 old=cache[(p.previousBase+candidate)*10+8];
        if(old.x>2 || old.y>1) { InterlockedOr(status[0],128u); return; }
    }
    if(invalidFrame) {
        stream[h]=ids;
        stream[h+1]=uint4(routing.xy,0,0);
        return;
    }
    Body a=body(ids.x),b=body(ids.y);
    float4 normal=asfloat(source[m+3]),material=asfloat(source[m+4]),scale=asfloat(source[m+5]);
    float2 torsion=asfloat(source[m+6].xy);
    Anchors f=correlate(a,b,normal.xyz,span,count,ids.w,p.offset+material.x);
    cache[c]=asuint(float4(f.nA,0));
    cache[c+1]=asuint(float4(f.nB,0));
    cache[c+2]=asuint(float4(f.a0,0));
    cache[c+3]=asuint(float4(f.a1,0));
    cache[c+4]=asuint(float4(f.b0,0));
    cache[c+5]=asuint(float4(f.b1,0));
    if(f.count>0) cache[c+6]=asuint(float4(rotate(a.q,f.a0)+a.pos,0));
    if(f.count>1) cache[c+7]=asuint(float4(rotate(a.q,f.a1)+a.pos,0));
    cache[c+8]=uint4(f.count,0,f.id0,f.id1);
    cache[c+9]=uint4(span.w,count!=0 ? source[m+6].z : 0xffffffffu,0,0);
    stream[h]=ids;
    stream[h+1]=routing;
    if(count==0) return;
    bool twist=p.pgs==0 && f.count==1 && any(torsion>0.0);
    stream[h+2].x=f.count*2+(twist ? 1u : 0u);
    stream[h+3]=asuint(float4(a.lin.w*scale.x,b.lin.w*scale.z,scale.y,scale.w));
    float factor=f.count==2 ? 0.5 : 1.0;
    stream[h+4]=asuint(float4(normal.xyz,material.y*factor));
    float3 t0=0,t1=0;
    if(f.count>0) {
        float3 rel=a.lin.xyz-b.lin.xyz;
        t0=rel-normal.xyz*inner(normal.xyz,rel);
        if(inner(t0,t0)<=0.0001)
            t0=abs(normal.x)<0.70710678 ? float3(0,-normal.z,normal.y) : float3(-normal.y,normal.x,0);
        // PxVec3::normalize divides by the rounded magnitude. A direct
        // reciprocal square root can perturb even an axis-aligned tangent.
        float sq=inner(t0,t0);
        precise float length0=sqrt(sq);
        if(length0>0.0) {
            // Keep the rounded sqrt separate from its reciprocal. The
            // normal-float floor prevents folding to rsqrt and is below
            // every nonzero FP32 square root.
            float root=max(length0,1.17549435e-38);
            precise float inv=1.0/root;
            t0*=inv;
        }
        t1=cross(normal.xyz,t0);
    }
    stream[h+5]=asuint(float4(t0,material.z*factor));
    stream[h+6]=asuint(float4(t1,0));
    float frictionBias=f.count!=0 && (ids.w&4u)==0 ? p.invStep : 0.0;
    stream[h+7]=asuint(float4(max(a.ang.w,b.ang.w),p.pgs!=0 ? normal.w : normal.w*p.step,p.bias,frictionBias));
}

void putRow(uint r,float4 ra,float4 rb,float2 response,float separation,float limit,float bias)
{
    stream[r]=asuint(ra);
    stream[r+1]=asuint(rb);
    stream[r+2]=asuint(float4(response,0,separation));
    stream[r+3]=asuint(float4(limit,bias,0,0));
}
float2 response(float3 ra,float3 rb,float4 mass,float lenSq)
{
    return mad(float2(inner(ra,ra),inner(rb,rb)),mass.zw,mass.xy*lenSq);
}

void prepareRows(uint m,uint h,uint c)
{
    uint4 ids=stream[h],routing=stream[h+1],span=source[m+2];
    if(ids.x==0xffffffffu || routing.w==0) return;
    Body a=body(ids.x),b=body(ids.y);
    float4 normal=asfloat(source[m+3]),material=asfloat(source[m+4]),mass=asfloat(stream[h+3]);
    float3 n=normal.xyz;
    float slop=max(a.slop,b.slop);
    float vnA=inner(n,a.lin.xyz),vnB=inner(n,b.lin.xyz),linearSpeed=vnA-vnB;
    float deepest=3.402823466e+38;
    uint r=p.patches*8+routing.z*4;
    for(uint j=0;j<routing.w;++j,r+=4) {
        float4 pt=pointAt(span.x+j),target=targetAt(span.x+j);
        float3 ra=cross(pt.xyz-a.pos,n),rb=cross(pt.xyz-b.pos,n);
        float angularSpeed=inner(ra,a.ang.xyz)-inner(rb,b.ang.xyz);
        float threshold=slop*(linearSpeed==0.0 ? 1.0 : max(angularSpeed/linearSpeed,1.0));
        ra=filterSlop(ra,threshold);
        rb=filterSlop(rb,threshold);
        float3 ia=inertia(a,ra),ib=inertia(b,rb);
        float2 resp=response(ia,ib,mass,inner(n,n));
        float wa=inner(ra,a.ang.xyz),wb=inner(rb,b.ang.xyz);
        float speed=linearSpeed+(wa-wb);
        float pen=pt.w-material.x;
        if(p.pgs!=0) {
            bool separated=pen>=0.0,colliding=-speed>pen*p.invDt;
            bool bounce=normal.w>0.0 && p.bounce>speed && colliding;
            float tv=mad(bounce ? -speed : 0.0,normal.w,inner(n,target.xyz))-speed;
            float c0,c1;
            if(normal.w<0.0) {
                float damping=separated && !colliding ? 0.0 : material.w;
                float nrdt=p.dt*normal.w;
                c0=p.dt*(damping-nrdt);
                c1=-nrdt*pen;
            } else {
                float scaled=separated ? pen*p.invDt : max(max(a.ang.w,b.ang.w),pen*(p.invDt*p.bias));
                bool speculative=(source[ids.x*8].w|source[ids.y*8].w)!=0;
                if(bounce && (!speculative || p.ccdMaxSeparation>=pen)) scaled=0;
                c0=tv-scaled;
                c1=tv-(bounce ? 0 : max(0.0,scaled));
            }
            putRow(r,float4(ia,tv),float4(ib,min(min(a.limit,b.limit),target.w)),resp,c0,c1,0);
            continue;
        }
        deepest=min(deepest,pen);
        float coeff=0;
        float bias=pen>0.0 ? -p.invStep : -p.invStep*p.bias;
        if(normal.w<0.0) {
            float damping=pen>0.0 && -speed*p.dt<=pen ? 0.0 : material.w;
            float nrdt=p.step*normal.w;
            coeff=p.step*(damping-nrdt);
            float unit=(ids.w&16u)!=0 ? 1.0 : resp.x+resp.y;
            bias=nrdt*(1.0/mad(coeff,unit,1.0))*unit;
        }
        float tv=inner(n,target.xyz);
        if(normal.w>0.0 && p.bounce>speed && -speed>pen*p.invDt) {
            tv=mad(-speed,normal.w,tv);
            pen=mad(tv,p.dt+pen/speed,pen);
        }
        if(a.kinematic) tv-=vnA+wa;
        if(b.kinematic) tv+=vnB+wb;
        putRow(r,float4(ia,coeff),float4(ib,tv),resp,pen,min(min(a.limit,b.limit),target.w),bias);
    }
    uint4 info=cache[c+8];
    for(uint j=0;j<info.x;++j) {
        float3 armA=rotate(a.q,asfloat(cache[c+2+j].xyz));
        float3 armB=rotate(b.q,asfloat(cache[c+4+j].xyz));
        float3 error=(armA+a.pos)-(armB+b.pos);
        uint id=(ids.w&2u)!=0 ? (j==0 ? info.z : info.w) : 0;
        float3 target=targetAt(span.x+id).xyz;
        if(p.pgs==0 && a.kinematic) target-=a.lin.xyz+cross(a.ang.xyz,armA);
        if(p.pgs==0 && b.kinematic) target+=b.lin.xyz+cross(b.ang.xyz,armB);
        for(uint axis=0;axis<2;++axis,r+=4) {
            float3 t=asfloat(stream[h+5+axis].xyz);
            float3 ra=filterSlop(cross(armA,t),slop),rb=filterSlop(cross(armB,t),slop);
            float3 ia=inertia(a,ra),ib=inertia(b,rb);
            if(p.pgs!=0) {
                float v0=inner(t,a.lin.xyz)+inner(ra,a.ang.xyz);
                float v1=inner(t,b.lin.xyz)+inner(rb,b.ang.xyz);
                putRow(r,float4(ia,inner(t,error)*p.invDt),float4(ib,inner(target,t)-(v0-v1)),
                       response(ia,ib,mass,1.0),0,0,0);
                continue;
            }
            putRow(r,float4(ia,inner(t,error)),float4(ib,inner(target,t)),response(ia,ib,mass,1.0),0,0,0);
        }
    }
    if(stream[h+2].x==3) {
        float2 torsion=asfloat(source[m+6].xy);
        stream[h+6].w=asuint(max(torsion.y,sqrt(max(0.0,-deepest)*torsion.x)));
        float3 ia=inertia(a,n),ib=inertia(b,n);
        float tv=(a.kinematic ? inner(n,a.ang.xyz) : 0.0)-(b.kinematic ? inner(n,b.ang.xyz) : 0.0);
        putRow(r,float4(ia,0),float4(ib,tv),response(ia,ib,mass,0.0),0,0,0);
    }
}

// Consecutive 13-word friction reports need not start on a vector boundary.
// A scalar atomic store avoids any read-modify-write of adjacent owners' words.
void storeWord(uint offset,uint value)
{
    uint old;
    InterlockedExchange(cache[p.reportBase+offset/4][offset%4],value,old);
}
void writeBack(uint h,uint c)
{
    if(stream[h].x==0xffffffffu) return;
    uint4 routing=stream[h+1],meta=cache[c+9];
    uint row=p.patches*8+routing.z*4;
    cache[c+8].y=stream[h+2].y;
    if(meta.y!=0xffffffffu)
        for(uint j=0;j<routing.w;++j) storeWord(meta.y+j,stream[row+4*j+2].z);
    if(meta.x==0xffffffffu) return;
    uint report=p.forceCount+13*meta.x;
    uint anchors=stream[h+2].x/2;
    storeWord(report+12,anchors);
    row+=routing.w*4;
    for(uint j=0;j<anchors;++j,row+=8) {
        float3 point=asfloat(cache[c+6+j].xyz);
        float ix=asfloat(stream[row+2].z),iy=asfloat(stream[row+6].z);
        float3 force=mad(asfloat(stream[h+5].xyz),float3(ix),asfloat(stream[h+6].xyz)*iy);
        for(uint k=0;k<3;++k) {
            storeWord(report+3*j+k,asuint(point[k]));
            storeWord(report+6+3*j+k,asuint(force[k]));
        }
    }
}

[numthreads(128,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.rowSize;
    if(i>=p.patches) return;
    uint m=p.bodies*8+i*7,h=i*8,c=(p.currentBase+i)*10;
    uint route=p.routeBase+i*3;
    if(p.width!=0) {
        uint index=status[route];
        m=index==0 ? 0 : p.bodies*8+(index-1)*7;
    }
    if(p.stage==0) {
        // A snapshot avoids racing the atomic status updates in prepareHeader.
        prepareHeader(m,h,c,route,status[p.claimBase-1]!=0);
        return;
    }
    if(status[0]!=0 || m==0 || (stream[h].w&0x80000000u)!=0) return;
    if(p.stage==1) prepareRows(m,h,c);
    else writeBack(h,c);
}
