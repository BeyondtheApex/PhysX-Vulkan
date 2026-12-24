// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// SDFConstruction.cu. Coarse sampling, block selection, exclusive scan,
// texture assembly. No subgroup assumptions or 8/16-bit storage required.
struct Params
{
    uint3 blocks;
    uint size;
    uint3 atlas;
    uint bytes;
    uint stage,items,row,slots;
    uint base,next;
    float band,error;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<float> dense;
// Four header words (active count, min, max, reserved), background,
// block flags / offsets / addresses, and successive scan levels.
[[vk::binding(1,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> packed;
groupshared float3 values[128];
groupshared uint sums[128];
uint3 coords(uint i,uint3 dims)
{
    uint y=i/dims.x;
    return uint3(i%dims.x,y%dims.y,y/dims.y);
}
uint index3(uint3 q,uint3 dims) { return q.x+dims.x*(q.y+dims.y*q.z); }
float interpolate(float a,float b,float t) { return fma(t,b-a,a); }
float coarse(float3 q)
{
    uint3 base=min(uint3(q),p.blocks-1);
    float3 t=q-float3(base);
    uint row=p.blocks.x+1,slice=row*(p.blocks.y+1);
    uint i=4+index3(base,p.blocks+1);
    float2 pair;
    [unroll] for(uint j=0;j<2;++j)
    {
        uint at=i+j*slice;
        float a=interpolate(asfloat(data[at]),asfloat(data[at+1]),t.x);
        float b=interpolate(asfloat(data[at+row]),asfloat(data[at+row+1]),t.x);
        pair[j]=interpolate(a,b,t.y);
    }
    return interpolate(pair.x,pair.y,t.z);
}
uint ordered(float value)
{
    uint bits=asuint(value);
    return bits^((bits>>31)!=0?0xffffffffu:0x80000000u);
}
float decoded(uint key)
{
    return asfloat(key^((key>>31)!=0?0x80000000u:0xffffffffu));
}
void mark(uint block,uint lane)
{
    uint3 b=coords(block,p.blocks);
    uint n=p.size+1;
    float3 acc=float3(3.402823466e38f,-3.402823466e38f,0);
    [loop] for(uint k=lane;k<n*n*n;k+=128)
    {
        uint3 q=coords(k,n.xxx);
        float value=dense[index3(b*p.size+q,p.blocks*p.size+1)];
        float low=coarse(fma(float3(q),(1.f/float(p.size)).xxx,float3(b)));
        acc=float3(min(acc.x,value),max(acc.y,value),max(acc.z,abs(value-low)));
    }
    values[lane]=acc;
    [unroll] for(uint step=64;step>0;step>>=1)
    {
        GroupMemoryBarrierWithGroupSync();
        if(lane<step)
        {
            float3 other=values[lane+step];
            acc=float3(min(acc.x,other.x),max(acc.y,other.y),max(acc.z,other.z));
            values[lane]=acc;
        }
    }
    if(lane==0)
    {
        bool needed=acc.x<=p.band && acc.y>=-p.band && acc.z>=p.error;
        data[p.slots+block]=needed?0x80000000u:0;
        if(needed)
        {
            InterlockedMin(data[1],ordered(acc.x));
            InterlockedMax(data[2],ordered(acc.y));
        }
    }
}
// Each level scans groups of 128. Propagate the group prefixes back down
// in later dispatches. The high bit travels with the original block.
void scan(uint group,uint lane)
{
    uint i=group*128+lane;
    uint input=0;
    if(i<p.items) input=data[p.base+i];
    uint value=p.base==p.slots?input>>31:input;
    uint running=value;
    [unroll] for(uint delta=1;delta<128;delta*=2)
    {
        sums[lane]=running;
        GroupMemoryBarrierWithGroupSync();
        if(lane>=delta) running+=sums[lane-delta];
        GroupMemoryBarrierWithGroupSync();
    }
    if(i<p.items) data[p.base+i]=(input&0x80000000u)|(running-value);
    if(lane==127) data[p.next+group]=running;
}
void populate(uint block,uint lane)
{
    if(lane==0)
    {
        uint code=data[p.slots+block];
        uint address=0xffffffffu;
        if((code&0x80000000u)!=0)
        {
            uint3 q=coords(code&0x7fffffffu,p.atlas);
            address=q.x|(q.y<<10)|(q.z<<20);
        }
        data[p.slots+block]=address;
        sums[0]=address;
    }
    GroupMemoryBarrierWithGroupSync();
    uint slot=sums[0];
    if(slot==0xffffffffu) return;
    uint3 tile=uint3(slot,slot>>10,slot>>20)&1023;
    uint3 source=coords(block,p.blocks)*p.size;
    uint n=p.size+1;
    float lo=decoded(data[1]),hi=decoded(data[2]);
    float inv=hi>lo?1.f/(hi-lo):0;
    [loop] for(uint k=lane;k<n*n*n;k+=128)
    {
        uint3 q=coords(k,n.xxx);
        float value=dense[index3(source+q,p.blocks*p.size+1)];
        uint j=index3(tile*n+q,p.atlas*n);
        if(p.bytes==4) packed[j]=asuint(value);
        else
        {
            float v=saturate((value-lo)*inv);
            uint code=uint(v*(p.bytes==1?255.f:65535.f));
            uint offset=p.bytes*j;
            InterlockedOr(packed[offset>>2],code<<((offset&3)*8));
        }
    }
}
[numthreads(128,1,1)]
void main(uint3 gid:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint group=gid.x+p.row*gid.y;
    if(p.stage==1 || p.stage==4)
    {
        if(group>=p.items) return;
        if(p.stage==1) mark(group,lane); else populate(group,lane);
        return;
    }
    uint i=group*128+lane;
    if(p.stage==2)
    {
        if(group<(p.items+127)/128) scan(group,lane);
        return;
    }
    if(i>=p.items) return;
    if(p.stage==0)
    {
        uint3 b=coords(i,p.blocks+1);
        data[4+i]=asuint(dense[index3(b*p.size,p.blocks*p.size+1)]);
    }
    else if(p.stage==3) data[p.base+i]+=data[p.next+group];
}
