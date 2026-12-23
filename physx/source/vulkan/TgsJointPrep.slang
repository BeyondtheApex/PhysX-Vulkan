// SPDX-License-Identifier: Apache-2.0
// Generate TGS or PGS rows from Px1DConstraint. Each invocation traverses
// its own sorted dependencies. The workgroup is not a hardware subgroup.
struct Params {
    uint patches,jobs,rows,width;
    float step,invStep,dt,invDt,lengthScale,bias;
    uint stage,bodies,start,pgs;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> src;
[[vk::binding(1,0)]] StructuredBuffer<float4> frames;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> arena;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;

static const uint spring=1,accel=2,bounce=4,keep=8,report=16,limit=32,angular=64;
static const uint forces=32,noPrep=256,rotEq=1024,linEq=2048;
static const float largest=3.402823466e38;

// Six previous bilateral equations, 21 floats per equation and invocation.
// Packing the two raw and two transformed angular axes avoids recomputing
// the transformed row after elimination (which changes FP32 rounding).
groupshared float4 basis[5*6*32];
groupshared float inverse[6*32];

float inner(float3 a,float3 b) { return mad(a.z,b.z,mad(a.x,b.x,a.y*b.y)); }
float3 inertia(uint id,float3 w)
{
    return mad(frames[id+6].xyz,w.z,mad(frames[id+4].xyz,w.x,frames[id+5].xyz*w.y));
}
float project(uint id,float3 l,float3 a)
{
    return inner(frames[id+2].xyz,l)+inner(frames[id+3].xyz,a);
}
uint hintOf(uint tag)
{
    uint hint=tag>>16;
    if(p.pgs==0 && (tag&angular)!=0 && (hint==linEq || hint==linEq+1)) hint-=1024;
    return hint;
}

bool validFrame(uint body)
{
    if(body>=p.bodies) return false;
    uint k=body*8;
    if(body<p.start && (frames[k+2].w!=0 || asuint(frames[k+7].z)!=uint(body!=0) ||
       any(frames[k+4].xyz!=0) || any(frames[k+5].xyz!=0) || any(frames[k+6].xyz!=0))) return false;
    if(!all(isfinite(frames[k+2])) || frames[k+2].w<0) return false;
    for(uint i=3;i<=6;i++) if(!all(isfinite(frames[k+i].xyz))) return false;
    return true;
}
bool validateInput(uint job,uint n)
{
    if(job>=p.jobs || n>20) return false;
    uint4 desc=src[job*4+3];
    if(desc.y!=n || desc.x>p.rows || n>p.rows-desc.x) return false;
    float4 scale=asfloat(src[job*4+2]);
    if(!all(isfinite(scale)) || any(scale<0) || !all(isfinite(asfloat(src[job*4]))) ||
       !all(isfinite(asfloat(src[job*4+1])))) return false;
    uint rotations=0,translations=0;
    for(uint i=0;i<n;i++) {
        uint r=p.jobs*4+(desc.x+i)*5;
        uint tag=src[r+4].z;
        uint hint=hintOf(tag);
        rotations+=uint(hint==rotEq);
        translations+=uint(hint==linEq);
        float4 l=asfloat(src[r+2]),a=asfloat(src[r+3]);
        if(!all(isfinite(asfloat(src[r]))) || !all(isfinite(asfloat(src[r+1]))) ||
           !all(isfinite(l)) || !all(isfinite(a)) || l.w>a.w ||
           ((tag&(spring|bounce))!=0 && !all(isfinite(asfloat(src[r+4].xy))))) return false;
    }
    return (desc.z&noPrep)!=0 || (rotations<=(p.pgs!=0 ? 6u : 3u) && translations<=6);
}

struct Jac {
    float4 l0,a0; // w = geometric error, target speed
    float3 l1,a1,i0,i1;
};
void saveEquation(uint j,Jac v,float4 mass)
{
    basis[j]=v.l0;
    basis[j+192]=v.a0;
    basis[j+384]=float4(v.l1,v.a1.x);
    basis[j+576]=float4(v.a1.yz,v.i0.xy);
    basis[j+768]=float4(v.i0.z,v.i1);
    precise float3 s0=mad(v.l0.xyz,v.l0.xyz*mass.x,v.l1*(v.l1*mass.z));
    precise float3 s1=mad(v.i0*mass.y,v.i0,(v.i1*mass.w)*v.i1);
    precise float3 s=s0+s1;
    precise float d=(s.x+s.y)+s.z;
    inverse[j]=d>0 ? 1.0/d : 0.0;
}
void eliminate(uint j,inout Jac v,float4 mass)
{
    float4 l0=basis[j],a0=basis[j+192],q=basis[j+384],r=basis[j+576],s=basis[j+768];
    float3 l1=q.xyz,a1=float3(q.w,r.xy),i0=float3(r.zw,s.x),i1=s.yzw;
    float inv=inverse[j];
    precise float3 s0=mad(v.l1,(l1*mass.z)*inv,v.l0.xyz*((l0.xyz*mass.x)*inv));
    precise float3 s1=mad(v.i1,(i1*mass.w)*inv,v.i0*((i0*mass.y)*inv));
    precise float3 sum=s0+s1;
    precise float t=(sum.x+sum.y)+sum.z;
    v.l0=mad(-l0,t,v.l0);
    v.a0=mad(-a0,t,v.a0);
    v.l1=mad(-l1,t,v.l1);
    v.a1=mad(-a1,t,v.a1);
    v.i0=mad(-i0,t,v.i0);
    v.i1=mad(-i1,t,v.i1);
}

void generate(uint h,uint job,uint lane)
{
    uint4 desc=src[job*4+3];
    bool preprocess=(desc.z&noPrep)==0;
    uint ia=arena[h].x*8,ib=arena[h].y*8;
    float4 s=asfloat(src[job*4+2]);
    float4 mass=s*float4(frames[ia+2].w,1,frames[ib+2].w,1);
    float4 ra=asfloat(src[job*4]),rb=asfloat(src[job*4+1]);
    uint base=p.patches*8+arena[h+1].z*4;
    uint first=p.jobs*4+desc.x*5;
    uint order[20];
    // Only TGS normalises angular hints before stable insertion sorting. Sorting is
    // still required when preprocessing has been disabled by the caller.
    for(uint i=0;i<desc.y;i++) {
        uint key=(hintOf(src[first+5*i+4].z)<<16)|i;
        uint j=i;
        while(j>0) {
            uint prior=order[j-1];
            if(prior<=key) break;
            order[j]=prior;
            j--;
        }
        order[j]=key;
    }
    uint eq=0,axes=0,previous=0;
    for(uint k=0;k<8;k++) arena[base+k]=uint4(0);
    for(uint row=0;row<desc.y;row++) {
        uint hint=order[row]>>16,group=hint>>8;
        uint r=first+(order[row]&65535)*5;
        float4 b=asfloat(src[r+2]),d=asfloat(src[r+3]);
        uint flags=src[r+4].z&65535;
        float2 mods=asfloat(src[r+4].xy);
        Jac v;
        v.l0=asfloat(src[r]);
        v.a0=asfloat(src[r+1]);
        v.l1=b.xyz;
        v.a1=d.xyz;
        v.i0=inertia(ia,v.a0.xyz);
        v.i1=inertia(ib,v.a1);
        if(preprocess && (group==4 || group==8)) {
            if(group!=previous) eq=0;
            for(uint j=0;j<eq;j++) eliminate(32*j+lane,v,mass);
            if((hint&255)==0) {
                saveEquation(32*eq+lane,v,mass);
                eq++;
            }
        }
        previous=group;
        float respA=mad(inner(v.l0.xyz,v.l0.xyz)*frames[ia+2].w,s.x,inner(v.i0,v.i0)*s.y);
        float respB=mad(inner(v.l1,v.l1)*frames[ib+2].w,s.z,inner(v.i1,v.i1)*s.w);
        float unit=respA+respB;
        float recip=unit>1e-12 ? 1.0/unit : 0.0;
        float vel0=project(ia,v.l0.xyz,v.a0.xyz),vel1=project(ib,v.l1,v.a1);
        if(p.pgs!=0) {
            float c0,c1;
            float closing=vel1-vel0,rebound=closing*mods.x;
            if((flags&spring)!=0) {
                c0=mad(p.dt*p.dt,mods.x,p.dt*mods.y);
                c1=p.dt*mad(mods.y,v.a0.w,-mods.x*v.l0.w);
            } else if((flags&bounce)!=0 && closing>mods.y && rebound*v.l0.w<=0 && rebound!=0) {
                c0=c1=rebound;
            } else {
                c0=mad(-v.l0.w*p.bias,p.invDt,v.a0.w);
                c1=(flags&keep)!=0 ? c0 : v.a0.w;
            }
            float scale=(flags&limit)!=0 && (desc.z&forces)!=0 ? p.dt : 1.0;
            uint dst=base+8+row*6;
            uint bits=((flags&spring)<<5)|((flags&accel)<<6)|((flags&report)>>3);
            // Preserve the raw world angular axis for force reports even
            // for singular inertia. The solve consumes only transformed axes.
            arena[dst]=asuint(float4(v.l0.xyz,c0));
            arena[dst+1]=asuint(float4(v.l1,c1));
            arena[dst+2]=asuint(float4(v.i0,respA));
            arena[dst+3]=asuint(float4(v.i1,respB));
            arena[dst+4]=asuint(float4(b.w*scale,d.w*scale,vel0-vel1,v.a0.x));
            arena[dst+5]=uint4(bits,0,asuint(v.a0.yz));
            continue;
        }
        float initial=(asuint(frames[ib+7].z)!=0 ? vel1 : 0)-(asuint(frames[ia+7].z)!=0 ? vel0 : 0);
        float error=v.l0.w,target=v.a0.w;
        bool spin=(flags&angular)!=0;
        float maxBias=spin ? p.invDt*0.75 : p.invDt*15*p.lengthScale;
        float scale=-p.invStep*p.bias,mul=-1;
        float bias=error*scale,speed=target+initial;
        if((flags&spring)!=0) {
            precise float coeff=p.step*mad(p.step,mods.x,mods.y);
            precise float drive=p.step*(mods.y*target);
            bool acceleration=(flags&accel)!=0;
            float x=1.0/mad(coeff,acceleration ? 1.0 : unit,1.0);
            float response=acceleration ? recip : 1.0;
            precise float springScale=(-x*mods.x)*p.step*response;
            precise float springMul=(-x*coeff)*response;
            scale=springScale;
            mul=springMul;
            bias=scale*error;
            // Fuse the drive term, leaving the prescribed motion rounded to FP32.
            precise float motion=-springMul*initial;
            speed=acceleration ? mad(x*drive,response,motion) : mad(x,drive,motion);
            maxBias=largest;
        } else if((flags&bounce)!=0) {
            float closing=vel1-vel0,rebound=closing*mods.x;
            if(closing>mods.y && rebound*error<=0 && rebound!=0) {
                maxBias=0;
                bias=0;
                scale=0;
                speed=rebound+initial;
            }
        }
        uint outFlags=((flags&spring)<<5)|((flags&accel)<<6)|((flags&report)>>3)|((flags&keep)>>1)|((hint&1)<<6);
        if(preprocess) {
            if(hint==rotEq) {
                outFlags|=8;
                arena[base+axes]=asuint(float4(v.i0*s.y,recip));
                arena[base+3+axes]=asuint(float4(v.i1*s.w,error));
                axes++;
            } else if((hint&linEq)!=0) outFlags|=16;
        }
        float driveScale=(flags&limit)!=0 && (desc.z&forces)!=0 ? p.dt : 1.0;
        uint dst=base+8+row*6;
        arena[dst]=asuint(float4(v.l0.xyz,bias));
        arena[dst+1]=asuint(float4(v.l1,scale));
        arena[dst+2]=asuint(float4(spin ? v.a0.xyz : float3(0),mul));
        arena[dst+3]=asuint(float4(spin ? v.a1 : float3(0),speed));
        arena[dst+4]=asuint(float4(b.w*driveScale,d.w*driveScale,maxBias,float(spin)));
        arena[dst+5]=uint4(outFlags,0,0,0);
    }
    arena[h].w=0x80000000u|uint(ra.w!=largest || rb.w!=largest);
    arena[h+2]=uint4(0,desc.y,0,axes);
    arena[h+3]=asuint(float4(ra.xyz,mass.x));
    arena[h+4]=asuint(float4(rb.xyz,mass.z));
    arena[h+5]=asuint(float4(s.yw,ra.w*p.dt,rb.w*p.dt));
    arena[h+6]=arena[h+7]=uint4(0);
}

[numthreads(32,1,1)]
void main(uint3 tid:SV_DispatchThreadID,uint lane:SV_GroupIndex)
{
    uint i=tid.x+tid.y*p.width;
    if(i>=p.patches) return;
    uint h=i*8;
    uint4 ids=arena[h];
    if(ids.x==0xffffffffu || (ids.w&0x80000000u)==0) return;
    uint4 meta=arena[h+2];
    if(p.stage==0) {
        if(!validateInput(meta.z,meta.y) || !validFrame(ids.x) || !validFrame(ids.y))
            InterlockedOr(status[0],262144u);
    } else if(status[0]==0) generate(h,meta.z,lane);
}
