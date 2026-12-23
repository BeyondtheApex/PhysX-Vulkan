// SPDX-License-Identifier: Apache-2.0
struct Push { uint capacity,tiles,stage,speculative; float scale,distance; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<float4> state;
[[vk::binding(1,0)]] StructuredBuffer<uint> metadata;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> status;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> result;
groupshared float3 lower[128];
groupshared float3 upper[128];

float3 load3(uint at)
{
    return asfloat(uint3(result[at],result[at+1],result[at+2]));
}

void save3(uint at,float3 value)
{
    uint3 words=asuint(value);
    result[at]=words.x;
    result[at+1]=words.y;
    result[at+2]=words.z;
}

void fail(uint bits)
{
    uint prior;
    InterlockedOr(result[0],bits,prior);
}

[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint live=metadata[0];
    if(p.stage==4)
    {
        if(lane==0 && live!=0) { uint prior; InterlockedOr(status[0],live,prior); }
        return;
    }
    // The leaf dispatch rebinds state to the completed bounds and result
    // to the shared shape cache. Preserve pose, flags and leaf filters.
    if(p.stage==3)
    {
        if(lane!=0) return;
        uint error=asuint(state[0].x);
        if(error!=0)
        {
            uint prior;
            InterlockedOr(status[0],error,prior);
            return;
        }
        uint at=p.capacity*16;
        if(live!=0)
        {
            save3(at+8,state[0].yzw);
            save3(at+11,state[1].xyz);
        }
        result[at+15]=live!=0?1:0;
        return;
    }
    float3 lo=asfloat(0x7f7fffffu).xxx,hi=-lo;
    if(p.stage<2)
    {
        uint error=status[0];
        if(error!=0 || live>p.capacity)
        {
            if(group.x==0 && lane==0) fail(error!=0?error:1);
            live=0;
        }
        // Keep CUDA's 1024-element spatial tiles without a fixed warp width.
        uint base=group.x*1024;
        for(uint i=base+lane;i<min(base+1024,live);i+=128)
        {
            float3 pos=state[i].xyz;
            float radius=0.0f;
            if(p.speculative!=0)
            {
                float3 origin=state[2*p.capacity+i].xyz;
                precise float3 offset=(pos-origin)*p.scale;
                pos=origin+offset;
                // 5.9.1 sm_86 contracts x into y*y, then adds z*z.
                radius=sqrt(fma(offset.z,offset.z,fma(offset.x,offset.x,offset.y*offset.y)));
            }
            float3 a=pos-radius,b=pos+radius;
            if(!all(isfinite(a)) || !all(isfinite(b))) fail(0x40000000u);
            lo=min(lo,a);
            hi=max(hi,b);
        }
    }
    else
    {
        if(result[0]!=0)
        {
            if(lane==0) { uint prior; InterlockedOr(status[0],result[0],prior); }
            return;
        }
        if(live==0) return;
        for(uint i=lane;i<p.tiles;i+=128)
        {
            lo=min(lo,load3(10+6*i));
            hi=max(hi,load3(13+6*i));
        }
    }
    lower[lane]=lo;
    upper[lane]=hi;
    GroupMemoryBarrierWithGroupSync();
    for(uint halfSize=64;halfSize>0;halfSize>>=1)
    {
        if(lane<halfSize)
        {
            lower[lane]=min(lower[lane],lower[lane+halfSize]);
            upper[lane]=max(upper[lane],upper[lane+halfSize]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if(lane!=0) return;
    lo=lower[0];
    hi=upper[0];
    if(p.stage!=2)
    {
        uint at=10+6*group.x;
        if(p.stage==1)
        {
            lo=min(lo,load3(at));
            hi=max(hi,load3(at+3));
        }
        save3(at,lo);
        save3(at+3,hi);
        return;
    }
    lo-=p.distance;
    hi+=p.distance;
    precise float3 center=(lo+hi)*.5f;
    if(!all(isfinite(center)) || !all(isfinite(lo)) || !all(isfinite(hi)))
    {
        uint prior;
        InterlockedOr(status[0],0x40000000u,prior);
        fail(0x40000000u);
        return;
    }
    save3(1,lo);
    save3(4,hi);
    save3(7,center);
}
