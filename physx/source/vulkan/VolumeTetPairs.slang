// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Positional projection equivalent to sb_solveOutputSoftBodyAttachmentDeltaVLaunch.
#include "VolumeGeometry.slangh"
struct Push { uint n,other,first,count,row,flip; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> data;
[[vk::binding(1,0)]] StructuredBuffer<float4> localState;
[[vk::binding(2,0)]] StructuredBuffer<float4> otherState;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> work;
#include "VolumeScatter.slangh"

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+id.y*p.row;
    if(i>=p.count) return;
    uint base=4*(i+p.first);
    uint a=base+2*p.flip,b=base+2*(1-p.flip);
    uint4 ia=data[a],ib=data[b];
    if(any(ia>=p.n) || any(ib>=p.other)) { fail(0x08000000); return; }
    float4 wa=asfloat(data[a+1]),wb=asfloat(data[b+1]);
    float4 a0=localState[ia.x],a1=localState[ia.y],a2=localState[ia.z],a3=localState[ia.w];
    float4 b0=otherState[ib.x],b1=otherState[ib.y],b2=otherState[ib.z],b3=otherState[ib.w];
    float3 x=combine(a0,a1,a2,a3,wa).xyz;
    float3 y=combine(b0,b1,b2,b3,wb).xyz;
    precise float4 ma=wa*float4(a0.w,a1.w,a2.w,a3.w);
    precise float4 mb=wb*float4(b0.w,b1.w,b2.w,b3.w);
    float ra=fma(ma.w,wa.w,inner(ma.xyz,wa.xyz));
    float rb=fma(mb.w,wb.w,inner(mb.xyz,wb.xyz));
    float response=ra+rb;
    if(!isfinite(response) || !all(isfinite(y-x))) { fail(0x08000000); return; }
    if(response<=0) return;
    precise float3 delta=(y-x)*(1.f/response);
    [unroll] for(uint j=0;j<4;++j)
    {
        if(ma[j]<=0) continue;
        float3 dx=delta*ma[j];
        for(uint k=0;k<3;++k) scatter(ia[j],k,dx[k]);
        scatter(ia[j],3,1.f);
    }
}
