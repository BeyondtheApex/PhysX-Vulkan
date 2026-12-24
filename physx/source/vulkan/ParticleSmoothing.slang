// SPDX-License-Identifier: Apache-2.0
// Both CUDA smoothing entry points use the same cubic distance weight.
// Scene inputs use solver order. Standalone inputs use z,y,x cell order,
// followed by original particle index, and have no neighbor-count cutoff.
struct Push
{
    uint n,width,points,phase,original,counts,indices,stride;
    float distance,invDistance,distanceSq,strength;
    uint radius;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> status;
[[vk::binding(1,0)]] StructuredBuffer<uint> data;
[[vk::binding(2,0)]] StructuredBuffer<uint> neighbors;
[[vk::binding(3,0)]] RWStructuredBuffer<float4> result;

float4 positionAt(uint i)
{
    uint a=p.points+4*i;
    return asfloat(uint4(data[a],data[a+1],data[a+2],data[a+3]));
}

bool fluid(uint i)
{
    return (data[p.phase+i]&(1u<<22))!=0;
}

float weight(float distance)
{
    float d=distance*p.invDistance;
    return fma(-d*d,d,1.0f);
}

void accumulate(float3 xi,float3 xj,inout float3 sum,inout float total)
{
    float3 a=xi-xj;
    float d2=fma(a.z,a.z,fma(a.x,a.x,a.y*a.y));
    if(d2>0.0f && d2<p.distanceSq)
    {
        float w=weight(sqrt(d2));
        sum=fma(xj,w.xxx,sum);
        total+=w;
    }
}

int4 cell(uint i)
{
    uint a=p.indices+4*i;
    return asint(uint4(neighbors[a],neighbors[a+1],neighbors[a+2],neighbors[a+3]));
}

bool before(int3 a,int3 b)
{
    if(a.z!=b.z) return a.z<b.z;
    if(a.y!=b.y) return a.y<b.y;
    return a.x<b.x;
}

uint lowerBound(int3 first)
{
    uint lo=0,hi=p.n;
    while(lo<hi)
    {
        uint mid=(lo+hi)>>1;
        if(before(cell(mid).xyz,first)) lo=mid+1;
        else hi=mid;
    }
    return lo;
}

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+id.y*p.width;
    if(i>=p.n || status[0]!=0) return;
    float total=0.0f;
    float3 sum=float3(0.0f);
    float4 xi;
    uint dst;
    if(p.stride!=0)
    {
        xi=positionAt(i);
        dst=data[p.original+i];
        if(fluid(i))
        {
            uint count=neighbors[p.counts+i];
            for(uint k=0;k<count;++k)
            {
                uint j=neighbors[p.indices+i+k*p.stride];
                if(fluid(j)) accumulate(xi.xyz,positionAt(j).xyz,sum,total);
            }
        }
    }
    else
    {
        int4 entry=cell(i);
        dst=uint(entry.w);
        xi=positionAt(dst);
        if(entry.z!=0x7fffffff && p.radius>1)
        {
            // A finer grid may have arbitrarily many empty cells. Search
            // the occupied z slab, keeping subtraction unsigned so the
            // full signed-coordinate span is representable.
            uint base=asuint(entry.z)^0x80000000u;
            uint zmin=base-min(base,p.radius),zmax=base+min(~base,p.radius);
            int low=asint(0x80000000u);
            uint start=lowerBound(int3(low,low,asint(zmin^0x80000000u)));
            for(uint j=start;j<p.n;++j)
            {
                int4 other=cell(j);
                if(other.z==0x7fffffff || (asuint(other.z)^0x80000000u)>zmax) break;
                uint2 delta=asuint(max(entry.xy,other.xy))-asuint(min(entry.xy,other.xy));
                if(all(delta<=p.radius)) accumulate(xi.xyz,positionAt(uint(other.w)).xyz,sum,total);
            }
        }
        else if(entry.z!=0x7fffffff)
        {
            for(int z=-1;z<=1;++z)
            for(int y=-1;y<=1;++y)
            {
                int3 first=entry.xyz+int3(-1,y,z);
                uint firstIndex=lowerBound(first);
                for(uint j=firstIndex;j<p.n;++j)
                {
                    int4 other=cell(j);
                    if(other.z!=first.z || other.y!=first.y || other.x>entry.x+1) break;
                    accumulate(xi.xyz,positionAt(uint(other.w)).xyz,sum,total);
                }
            }
        }
    }
    if(total>0.0f)
    {
        float factor=4.0f*weight(p.distance*0.5f);
        float blend=min(1.0f,total/factor)*p.strength;
        float3 mean=sum*(1.0f/total);
        xi.xyz=fma(mean-xi.xyz,blend.xxx,xi.xyz);
    }
    result[dst]=xi;
}
