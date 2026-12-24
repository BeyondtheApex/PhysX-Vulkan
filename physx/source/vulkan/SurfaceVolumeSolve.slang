// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// sb_clothContactPrepareLaunch and tetVertexCollisionConstraint in softBody.cu
#include "VolumeGeometry.slangh"
struct Push
{
    uint n,tets,collisionTets,entries,slots,vertices,header,contacts,stage;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> data;
[[vk::binding(1,0)]] StructuredBuffer<uint4> state;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> work;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> rows;
#include "VolumeMapping.slangh"

void mapRow(uint at)
{
    uint4 pair=rows[at];
    uint cell;
    float4 w;
    if(!mapPoint(pair.y,asfloat(rows[at+1].xyz),cell,w))
    {
        fail(0x200000);
        rows[at].x=0xffffffff;
        return;
    }
    uint4 ids=tet(cell);
    if(any(ids>=p.n))
    {
        fail(0x200000);
        rows[at].x=0xffffffff;
        return;
    }
    rows[at].z=asuint(.5f*(asfloat(pair.z)+asfloat(data[4*p.tets+cell])));
    rows[at+1]=asuint(w);
    rows[at+3]=ids;
}

void accumulate(uint id,float3 value)
{
    for(uint k=0;k<3;++k) scatter(id,k,value[k]);
    scatter(id,3,1.f);
}

void constrain(uint at,uint4 pair)
{
    float4 w=asfloat(rows[at+1]),pen=asfloat(rows[at+2]);
    uint4 ids=rows[at+3];
    float4 a=asfloat(state[1+ids.x]),b=asfloat(state[1+ids.y]);
    float4 c=asfloat(state[1+ids.z]),d=asfloat(state[1+ids.w]);
    uint offset=4*(2*p.vertices+pair.x);
    float4 cloth=asfloat(uint4(data[offset],data[offset+1],data[offset+2],data[offset+3]));
    float4 masses=float4(a.w,b.w,c.w,d.w);
    float3 rel=cloth.xyz-combine(a,b,c,d,w).xyz;
    float normalShift=inner(rel,pen.xyz);
    if(p.stage==1)
    {
        precise float4 squared=w*w;
        float denom=cloth.w+fma(squared.w,d.w,inner(squared.xyz,masses.xyz));
        if(!isfinite(denom) || !isfinite(normalShift)) { fail(0x400000); return; }
        rows[at].y=asuint(denom==0?0.f:1.f/denom);
        rows[at+2].w=asuint(pen.w-normalShift);
        return;
    }
    float inv=asfloat(pair.y),friction=asfloat(pair.z),lambda=asfloat(pair.w);
    float dn=max(-(pen.w+normalShift)*inv,-lambda);
    precise float3 impulse=dn*pen.xyz;
    float3 tangent=fma(-normalShift.xxx,pen.xyz,rel);
    float mag=sq(tangent);
    if(friction!=0 && mag>1.e-14f)
    {
        tangent*=inverseLength(sqrt(mag));
        float df=min(max(0.f,inner(rel,tangent)*inv),friction*abs(dn));
        impulse=fma((-.5f*df).xxx,tangent,impulse);
    }
    if(!all(isfinite(impulse)) || !isfinite(lambda+dn)) { fail(0x400000); return; }
    rows[at].w=asuint(lambda+dn);
    rows[at+4]=asuint(float4(cloth.w*impulse,cloth.w));
    [unroll] for(uint k=0;k<4;++k)
        if(masses[k]!=0 && w[k]>1.e-6f) accumulate(ids[k],-masses[k]*w[k]*impulse);
}

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint2 range=rows[p.header].xy;
    uint i=range.x+id.x+id.y*(65535u*128);
    if(i>=range.y) return;
    uint at=p.contacts+5*i;
    uint4 pair=rows[at];
    if(pair.x>=p.vertices) return;
    if(p.stage==0) mapRow(at);
    else if(p.stage==3)
    {
        float4 shift=asfloat(rows[at+4]);
        if(shift.w!=0) accumulate(pair.x,shift.xyz);
    }
    else constrain(at,pair);
}
