// SPDX-License-Identifier: Apache-2.0
#include "VolumeConstitutive.slangh"

struct Push { uint count,vertices,offset,stage,row; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> data;
[[vk::binding(1,0)]] StructuredBuffer<uint4> state;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> result;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;

void reject(uint code) { InterlockedOr(status[0],code); }
float3 point(uint id) { return asfloat(state[p.offset+id].xyz); }
void column(uint start,float3 v)
{
    result[start]=asuint(v.x);
    result[start+1]=asuint(v.y);
    result[start+2]=asuint(v.z);
}

// The first column of R rounds its x product first, the other two
// round y first. A change of contraction here is amplified by stiffness.
float3 localColumn(Frame r,float3 v)
{
    precise float3 first=float3(r.x.x,r.y.y,r.z.y)*v.xyy;
    precise float3 pair=fma(float3(r.x.y,r.y.x,r.z.x),v.yxx,first);
    return fma(float3(r.x.z,r.y.z,r.z.z),v.zzz,pair);
}

[numthreads(128,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    uint i=index.x+p.row*index.y;
    if(i>=p.count) return;
    uint at=1+5*i;
    uint4 ids=data[at];
    if(any(ids>=p.vertices)) { reject(0x10000); return; }
    float3 a=point(ids.x);
    Frame edges=frame(point(ids.y)-a,point(ids.z)-a,point(ids.w)-a);
    Frame rest=frame(asfloat(data[at+1].xyz),asfloat(data[at+2].xyz),asfloat(data[at+3].xyz));
    Frame f=product(edges,rest);
    uint r=4*i;
    float4 q=asfloat(uint4(result[r],result[r+1],result[r+2],result[r+3]));
    if(p.stage==0)
    {
        if(all(q==0)) q=asfloat(data[0]);
        q=polar(f,q,100);
        if(!all(isfinite(q)) || abs(dot(q,q)-1)>.001f) { reject(0x20000); return; }
        column(r,q.xyz);
        result[r+3]=asuint(q.w);
        return;
    }

    Frame rot=orientation(q,false);
    f=frame(localColumn(rot,f.x),localColumn(rot,f.y),localColumn(rot,f.z));
    float2 props=asfloat(data[at+4].xy);
    float E=props.x,nu=props.y;
    if(!all(isfinite(props)) || E<0 || nu<0 || nu>.5f) { reject(0x40000); return; }
    float3 diag=float3(f.x.x,f.y.y,f.z.z)-1.f;
    float3 shear=(float3(f.x.y,f.x.z,f.y.z)+float3(f.y.x,f.z.x,f.z.y))*.5f;
    float trace=diag.x+diag.y+diag.z;
    float3 delta=diag-diag.yzx;
    float coefficient=sqrt(squared(delta))*.7071067811865475f;
    uint start=4*p.count+9*i;
    if(!all(isfinite(diag)) || !all(isfinite(shear)) || !isfinite(trace) || !isfinite(coefficient))
    { reject(0x80000); return; }
    if(nu==.5f)
    {
        // The CUDA Lamé conversion is singular at the allowed endpoint.
        // Preserve its IEEE classes without relying on SPIR-V division by
        // zero, and keep the finite collision coefficient independent.
        const uint nanBits=0x7fc00000u;
        uint pressure=E==0 || trace==0 ? nanBits : (trace<0?0xff800000u:0x7f800000u);
        [unroll] for(uint k=0;k<9;++k) result[start+k]=(k%4==0)?pressure:nanBits;
        result[13*p.count+i]=asuint(coefficient);
        return;
    }
    precise float lambda=(E*nu)/((1.f+nu)*(1.f-2.f*nu));
    precise float mu=(.5f*E)/(1.f+nu);
    lambda=fma(mu,5.f/6.f,lambda);
    mu*=4.f/3.f;
    precise float3 normal=fma((2.f*mu).xxx,diag,(lambda*trace).xxx);
    shear*=2.f*mu;
    if(!all(isfinite(normal)) || !all(isfinite(shear)) || !isfinite(coefficient))
    { reject(0x80000); return; }
    column(start,float3(normal.x,shear.x,shear.y));
    column(start+3,float3(shear.x,normal.y,shear.z));
    column(start+6,float3(shear.y,shear.z,normal.z));
    result[13*p.count+i]=asuint(coefficient);
}
