// SPDX-License-Identifier: Apache-2.0
#define ARTICULATION_SHARED_RESPONSE
#include "ArticulationMath.slangh"

// Cache a contiguous tile of the tree. Parents outside it are always in a
// completed tile and can be read from the packed, permanent response array.
static const uint tileSize=32;
groupshared Pair tile[tileSize*6];
groupshared uint rejected;

Pair parentVelocity(uint parent,uint first,Pair impulse)
{
    Pair result=(Pair)0;
    [unroll] for(uint j=0;j<3;++j)
    {
        Pair even,odd;
        if(parent>=first)
        {
            uint at=(parent-first)*6+2*j;
            even=tile[at];
            odd=tile[at+1];
        }
        else readResponseColumns(parent,j,even,odd);
        result=applyResponseColumns(result,even,odd,j,impulse);
    }
    return pairOf(-result.top,-result.bottom);
}

Pair evaluate(uint i,uint first,Pair unit)
{
    Link l=links[i];
    float3 q;
    Pair impulse=parentImpulse(i,l,pairOf(-unit.top,-unit.bottom),q);
    Pair v=translateParent(i,l,parentVelocity(l.parent,first,impulse));
    return jointVelocity(l,projectedRhs(l,v,q),v);
}

[numthreads(6,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint a=group.x+group.y*p.rowSize;
    if(a>=p.trees) return;
    // All lanes must make the same decision even when another tree reports
    // an error during this dispatch.
    if(lane==0)
    {
        uint status;
        InterlockedOr(scratch[0].x,0,status);
        rejected=status;
    }
    GroupMemoryBarrierWithGroupSync();
    if(rejected!=0) return;
    Tree t=trees[a];
    Pair unit=(Pair)0;
    if(lane<3) unit.top[lane]=1;
    else unit.bottom[lane-3]=1;
    for(uint first=t.first;first<t.first+t.count;first+=tileSize)
    {
        uint stop=min(first+tileSize,t.first+t.count);
        for(uint i=first;i<stop;++i)
        {
            uint at=(i-first)*6;
            Pair col;
            if(i==t.first) col=multiplySpatial(readMatrix(inverseBase(a)),unit);
            else col=evaluate(i,first,unit);
            tile[at+lane]=col;
            GroupMemoryBarrierWithGroupSync();
            uint dst=responseBase(i);
            if(lane<3)
            {
                Pair even=tile[at+lane*2],odd=tile[at+lane*2+1];
                put(dst+3*lane,float4(even.top,even.bottom.x));
                put(dst+3*lane+1,float4(even.bottom.yz,odd.top.xy));
                put(dst+3*lane+2,float4(odd.top.z,odd.bottom));
            }
            if(lane==3)
            {
                float m=max(tile[at].bottom.x,max(tile[at+1].bottom.y,tile[at+2].bottom.z));
                put(dst+9,float4(m*asfloat(links[i].flags.w),0,0,0));
            }
        }
        AllMemoryBarrierWithGroupSync();
    }
}
