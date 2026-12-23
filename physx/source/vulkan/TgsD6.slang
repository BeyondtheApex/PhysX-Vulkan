// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// D6 constraints from the PhysX 5.9.1 extension block. One invocation owns
// its descriptor, raw row slice and compact manifold. The following device
// prefix sum uses the actual row count, including soft limits and zero rows.
#ifdef LINK_D6
struct Params { uint count,jobs,rows,bodies,links,width,patches; };
[[vk::binding(3,0)]] StructuredBuffer<uint4> linkFrames;
#else
struct Params { uint count,jobs,rows,bodies,firstJoint,width; };
#endif
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> frames;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> status;

static const uint spring=1,accel=2,bounce=4,keep=8,report=16,driveLimit=32,angular=64;
static const uint eq=2048,inequality=2049,slerpHint=258;
static const float largest=3.402823466e38;
static const uint fault=524288;
float value(uint i) { return asfloat(data[i]); }
float3 read3(uint i) { return float3(value(i),value(i+1),value(i+2)); }
float4 read4(uint i) { return float4(read3(i),value(i+3)); }
void put3(uint i,float3 a)
{
    data[i]=asuint(a.x);
    data[i+1]=asuint(a.y);
    data[i+2]=asuint(a.z);
}
float inner(float3 a,float3 b) { return mad(a.z,b.z,mad(a.x,b.x,a.y*b.y)); }
float4 conjQ(float4 q) { return float4(-q.xyz,q.w); }
// Keep the same product rounding in the world and relative frame transforms.
// The twist decomposition is sensitive to an ulp of the scalar component.
float4 frameProduct(float4 a,float4 b)
{
    float3 v=mad(-a.zxy,b.yzx,mad(a.yzx,b.zxy,mad(a.xyz,b.w,b.xyz*a.w)));
    return float4(v,mad(-a.z,b.z,mad(-a.y,b.y,mad(-a.x,b.x,a.w*b.w))));
}
float4 mulQ(float4 a,float4 b)
{
    float3 v=mad(-a.zxy,b.yzx,mad(a.yzx,b.zxy,mad(b.xyz,a.w,a.xyz*b.w)));
    return float4(v,mad(-a.z,b.z,mad(-a.y,b.y,mad(a.w,b.w,-a.x*b.x))));
}
float3 cross3(float3 a,float3 b)
{
    precise float3 sub=a.zxy*b.yzx;
    return mad(a.yzx,b.zxy,-sub);
}
float3 rotateQ(float4 q,float3 v)
{
    v*=2;
    return mad(q.xyz,inner(q.xyz,v),mad(v,mad(q.w,q.w,-0.5),cross3(q.xyz,v)*q.w));
}
float3 unitAxis(uint i) { return float3(float(i==0),float(i==1),float(i==2)); }
float3 col(float4 q,uint i)
{
    float3 v=q.xyz*2;
    if(i==0) return float3(mad(-v.z,q.z,mad(-v.y,q.y,1)),mad(v.x,q.y,v.z*q.w),mad(v.x,q.z,-v.y*q.w));
    if(i==1) return float3(mad(v.x,q.y,-v.z*q.w),mad(-v.z,q.z,mad(-v.x,q.x,1)),mad(v.y,q.z,v.x*q.w));
    return float3(mad(v.x,q.z,v.y*q.w),mad(v.y,q.z,-v.x*q.w),mad(-v.y,q.y,mad(-v.x,q.x,1)));
}
float3 jacobian(float4 a,float4 b,uint i)
{
    float3 c=mad(b.xyz,a.w,a.xyz*b.w);
    float d=mad(a.w,b.w,-inner(a.xyz,b.xyz));
    float3 v=i==0 ? float3(d,c.z,-c.y) : i==1 ? float3(-c.z,d,c.x) : float3(c.y,-c.x,d);
    precise float3 j=(mad(a.xyz,b[i],b.xyz*a[i])+v)*0.5;
    return j;
}

struct Writer { uint first,n; float3 ra,rb; };
void writeRow(inout Writer w,float3 axis,float error,uint flags,uint hint,float speed,float lo,float hi,float2 mods,bool lower=false)
{
    if(w.n>=20) { InterlockedOr(status[0],fault); return; }
    uint r=w.first+20*w.n++;
    bool spin=(flags&angular)!=0;
    float3 l=spin ? float3(0) : axis;
    put3(r,l);
    data[r+3]=asuint(error);
    // The SDK's negative linear axis rounds the other product in each
    // cross component. Preserve the same fused term on lower limits.
    put3(r+4,spin ? axis : (lower ? -cross3(axis,w.ra) : cross3(w.ra,axis)));
    data[r+7]=asuint(speed);
    put3(r+8,l);
    data[r+11]=asuint(lo);
    put3(r+12,spin ? axis : (lower ? -cross3(axis,w.rb) : cross3(w.rb,axis)));
    data[r+15]=asuint(hi);
    data[r+16]=asuint(mods.x);
    data[r+17]=asuint(mods.y);
    data[r+18]=flags|(hint<<16);
    data[r+19]=0;
}
void lockAxis(inout Writer w,float3 axis,float error,uint flags)
{
    writeRow(w,axis,error,flags|report,eq,0,-largest,largest,float2(0));
}
void drive(inout Writer w,uint addr,float3 axis,float error,float speed,uint flags,uint hint)
{
    uint mode=data[addr+3]&0xffff;
    flags|=spring|driveLimit|((mode&1)!=0 ? accel : 0)|((mode&2)!=0 ? report : 0);
    writeRow(w,axis,error,flags,hint,speed,-value(addr+2),value(addr+2),read3(addr).xy);
}
void limitRow(inout Writer w,uint addr,float3 axis,float error,uint flags,bool cone,bool lower=false)
{
    float4 params=read4(addr);
    if(any(params.zw>0)) {
        if(error<0 || cone) writeRow(w,axis,error,flags|report|spring,0,0,-largest,largest,params.zw,lower);
    } else {
        flags|=report|(error>0 ? keep : 0)|(params.x>0 ? bounce : 0);
        writeRow(w,axis,error,flags,inequality,0,0,largest,params.xy,lower);
    }
}
void pair(inout Writer w,uint addr,float3 axis,float angle,float lo,float hi)
{
    limitRow(w,addr,-axis,angle-lo,angular,false);
    limitRow(w,addr,axis,hi-angle,angular,false);
}

// PxEllipseClamp in the two swing coordinates. Axis cases avoid a pole
// when starting Newton iteration on the shorter radius.
float2 ellipse(float2 v,float2 radii)
{
    float2 q=abs(v);
    if(radii.x>=radii.y && q.y<1e-6) return float2(v.x>0 ? radii.x : -radii.x,0);
    if(radii.x<radii.y && q.x<1e-6) return float2(0,v.y>0 ? radii.y : -radii.y);
    float2 e=radii*radii,h=radii*q;
    float t=max(h.x-e.x,h.y-e.y);
    float2 inv=0;
    for(uint i=0;i<20;++i) {
        inv=1/(t+e);
        precise float2 f=h*inv;
        f*=f;
        float err=f.x+f.y-1;
        if(err<1e-4) return e*v*inv;
        t=mad(-err,1.0/(-2.0*mad(f.y,inv.y,f.x*inv.x)),t);
    }
    float2 r=e*v*inv;
    return r*rsqrt(dot(r/radii,r/radii));
}
void coneLimit(inout Writer w,uint addr,float4 swing,float4 qa,float2 angles)
{
    float2 radii=float2(value(addr+4),value(addr+5));
    float2 clamped=ellipse(angles,radii);
    // Match the separate sine and cosine evaluations of the CUDA path.
    // A single native tan can move a coupled cone across its limit.
    float2 angle=clamped*0.25;
    float2 r=sin(angle)/cos(angle),d=clamped/(radii*radii);
    float r2=mad(r.y,r.y,r.x*r.x),a=1-r2,b=1/(1+r2),b2=b*b;
    float v1=2*a*b2,rd=mad(r.y,d.y,r.x*d.x);
    float3 v2=float3(a,2*r.y,-2*r.x);
    float3 line=mad(v1,v2,float3(-1,0,0));
    float3 normal=mad(v1,float3(-2*rd,2*d.y,-2*d.x),(-4*rd*(3-r2)*b2*b)*v2);
    float3 axis=cross3(line,normal)*rsqrt(inner(normal,normal));
    float error=inner(cross3(line,axis),rotateQ(swing,float3(1,0,0)));
    limitRow(w,addr,rotateQ(qa,axis),error,angular,true);
}

void emitDrives(inout Writer w,uint d,uint mask,float4 qa,float4 qb,float4 q,float3 offset)
{
    float3 error=read3(d+97)-offset;
    float3 speed=read3(d+100);
    for(uint i=0;i<3;i++) if((mask&(1u<<i))!=0)
        drive(w,d+69+4*i,col(qa,i),error[i],-speed[i],0,0);
    if((mask&120)==0) return;
    float4 target=read4(d+93);
    if(dot(q,target)<=0) target=-target;
    float3 angularSpeed=read3(d+103);
    if((mask&64)!=0) {
        float4 delta=mulQ(conjQ(target),q);
        float3 v=-rotateQ(qa,angularSpeed);
        for(uint i=0;i<3;i++) {
            float3 axis=value(d+89)!=0 ? jacobian(mulQ(qa,target),qb,i) : unitAxis(i);
            drive(w,d+89,axis,-delta[i],inner(axis,v),angular,slerpHint);
        }
    } else {
        float4 delta=mulQ(q,conjQ(target));
        float3 x=rotateQ(delta,float3(1,0,0));
        float3 e=float3(-2*delta.x,x.z,-x.y);
        for(uint i=0;i<3;i++) if((mask&(8u<<i))!=0)
            drive(w,d+81+4*i,col(qa,i),e[i],angularSpeed[i],angular,0);
    }
}

// The error of native inverse trig near a limit can switch the active
// constraint. Reduce to |x|<=tan(pi/8) before the FP32 odd polynomial.
float angle2(float y,float x)
{
    float a=abs(x),b=abs(y),hi=max(a,b);
    if(hi==0) return 0;
    float t=min(a,b)/hi;
    bool reduce=t>0.41421356237;
    if(reduce) t=(t-1)/(t+1);
    float r=-t*t;
    float s=mad(r,1.0/19,1.0/17);
    s=mad(r,s,1.0/15);
    s=mad(r,s,1.0/13);
    s=mad(r,s,1.0/11);
    s=mad(r,s,1.0/9);
    s=mad(r,s,1.0/7);
    s=mad(r,s,1.0/5);
    s=mad(r,s,1.0/3);
    float result=mad(t*r,s,t);
    if(reduce) result+=0.7853981633974483;
    if(b>a) result=1.5707963267948966-result;
    if(x<0) result=3.141592653589793-result;
    return y<0 ? -result : result;
}
float4 normalizeTwist(float4 q)
{
    return q*rsqrt(mad(q.w,q.w,q.x*q.x));
}
float magnitude(float squared)
{
    precise float estimate=sqrt(squared);
    if(estimate==0 || !isfinite(estimate)) return estimate;
    return mad(mad(-estimate,estimate,squared),0.5/estimate,estimate);
}
void emitLimits(inout Writer w,uint d,uint limited,uint locked,float4 qa,float4 qb,float4 q,float3 offset)
{
    uint modes=data[d+110];
    if((limited&56)!=0) {
        float4 twist=q.x!=0 ? normalizeTwist(float4(q.x,0,0,q.w)) : float4(0,0,0,1);
        float4 swing=mulQ(q,conjQ(twist));
        float2 angles=4*float2(angle2(swing.y,1+swing.w),angle2(swing.z,1+swing.w));
        float3 bx=col(qb,0);
        bool both=(limited&48)==48;
        if(both && (modes&0xff0000)!=0) coneLimit(w,d+55,swing,qa,angles);
        for(uint k=0;k<2;k++) {
            if((limited&(16u<<k))==0) continue;
            float bound=value(d+59+k);
            if(both || (locked&(32u>>k))!=0) {
                if((modes&0xff000000)!=0) {
                    float3 axis=rotateQ(mulQ(qa,swing),unitAxis(k+1));
                    pair(w,d+61,axis,angles[k],value(d+65+2*k),value(d+66+2*k));
                } else if(!both) pair(w,d+55,col(qa,k+1),angles[k],-bound,bound);
            } else {
                float3 other=col(qa,2-k);
                float3 axis=cross(other,bx)*(k==0 ? 1.0 : -1.0);
                float len=length(axis);
                float sine=clamp(inner(other,bx)*(k==0 ? -1.0 : 1.0),-1.0,1.0);
                float angle=angle2(sine,sqrt(mad(-sine,sine,1.0)));
                pair(w,d+55,len>0 ? axis/len : float3(0),angle,-bound,bound);
            }
        }
        if((limited&8)!=0) {
            // computePhi performs a second, guarded normalization. Keep
            // the rounded magnitude between the square root and reciprocal.
            precise float mag=magnitude(mad(twist.w,twist.w,twist.x*twist.x));
            if(mag!=0) twist*=1.0/mag;
            float cosine=clamp(twist.w,-1.0,1.0);
            float phi=angle2(sqrt(mad(-cosine,cosine,1.0)),cosine)*(twist.x<0 ? -2.0 : 2.0);
            pair(w,d+49,bx,phi,value(d+54),value(d+53));
        }
    }
    if((limited&7)==0) return;
    if((modes&255)!=0) {
        float3 v=0;
        for(uint i=0;i<3;++i) if((limited&(1u<<i))!=0) v=mad(col(qa,i),offset[i],v);
        // Evaluate the accumulated direction in component order, then
        // preserve the rounded magnitude before computing its reciprocal.
        precise float dist=sqrt(mad(v.z,v.z,mad(v.y,v.y,v.x*v.x)));
        if(dist>value(d+109)) {
            precise float inv=1.0/max(dist,1.17549435e-38);
            limitRow(w,d+26,v*inv,value(d+30)-dist,0,false);
        }
    }
    if((modes&0xff00)!=0) for(uint i=0;i<3;i++) {
        uint limit=d+31+6*i;
        float hi=value(limit+4),lo=value(limit+5);
        if((limited&(1u<<i))!=0 && lo<=hi) {
            float3 axis=col(qa,i);
            limitRow(w,limit,axis,hi-offset[i],0,false);
            limitRow(w,limit,-axis,offset[i]-lo,0,false,true);
        }
    }
}

void emitLocks(inout Writer w,uint locked,float4 qa,float4 qb,float4 q,float3 offset)
{
    uint spin=locked&56;
    if(spin==16 || spin==32) {
        float3 bx=col(qb,0),a=col(qa,spin==16 ? 2 : 1);
        lockAxis(w,cross(bx,a),-inner(bx,a),angular);
        spin=0;
    }
    float3 correction=0;
    for(uint i=0;i<3;i++) if((locked&(1u<<i))!=0) correction=mad(-col(qa,i),offset[i],correction);
    w.ra+=correction;
    for(uint i=0;i<3;i++) if((locked&(1u<<i))!=0) lockAxis(w,col(qa,i),-offset[i],0);
    for(uint i=0;i<3;i++) if((spin&(8u<<i))!=0) lockAxis(w,jacobian(qa,qb,i),-q[i],angular);
}

float4 pose(uint id,uint field)
{
#ifdef LINK_D6
    if(id>=p.bodies) return asfloat(linkFrames[11*(id-p.bodies)+2+field]);
#endif
    return asfloat(frames[id*8+field]);
}

[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint index=tid.x+p.width*tid.y;
    if(index>=p.count) return;
    uint pool=p.jobs*16;
    uint packet=pool+p.rows*20+index*116;
    uint job=data[packet];
    if(job>=p.jobs) { InterlockedOr(status[0],fault); return; }
    uint j=job*16,d=packet+4;
#ifdef LINK_D6
    uint lane=data[j+15];
    if(lane>=p.patches) { InterlockedOr(status[0],fault); return; }
    uint m=p.bodies*8+p.links+lane*7,total=p.bodies+p.links;
#else
    uint m=p.bodies*8+(p.firstJoint+job)*7,total=p.bodies;
#endif
    uint4 ids=frames[m];
    uint flags=data[j+14];
    uint first=p.rows-(p.count-index)*20;
    if(data[j+12]!=first || (flags&1024)==0 || ids.x>=total || ids.y>=total ||
       frames[m+2].w!=job || (ids.w&0x80000000u)==0) {
        InterlockedOr(status[0],fault);
        return;
    }
    Writer w=(Writer)0;
    w.first=pool+first*20;
    if((flags&4096)==0) {
        float3 a=pose(ids.x,0).xyz,b=pose(ids.y,0).xyz;
        float4 u=pose(ids.x,1),v=pose(ids.y,1);
        float3 ca=rotateQ(u,read3(d+8))+a,cb=rotateQ(v,read3(d+16))+b;
        float4 qa=frameProduct(u,read4(d+4)),qb=frameProduct(v,read4(d+12));
        if((flags&512)==0 && dot(qa,qb)<0) qb=-qb;
        float4 q=frameProduct(conjQ(qa),qb);
        float3 delta=(cb-ca)*2;
        float3 offset=mad(qa.xyz,inner(qa.xyz,delta),
                          mad(delta,mad(qa.w,qa.w,-0.5),cross3(delta,qa.xyz)*qa.w));
        if(!all(isfinite(q)) || !all(isfinite(offset))) { InterlockedOr(status[0],fault); return; }
        w.ra=cb-a;
        w.rb=cb-b;
        uint locked=data[d+106],limited=data[d+107],driving=data[d+108];
        if(driving!=0) emitDrives(w,d,driving,qa,qb,q,offset);
        if(limited!=0) emitLimits(w,d,limited,locked,qa,qb,q,offset);
        if(locked!=0) emitLocks(w,locked,qa,qb,q,offset);
        precise float3 anchor=w.ra+a;
        w.ra=anchor-a;
    }
    put3(j,w.ra);
    put3(j+4,w.rb);
    for(uint i=0;i<4;i++) data[j+8+i]=data[d+i];
    data[j+13]=w.n;
    frames[m+1].w=w.n;
}
