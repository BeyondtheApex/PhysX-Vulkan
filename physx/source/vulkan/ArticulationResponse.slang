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
        else
        {
            uint at=responseBase(parent)+3*j;
            float4 x=asfloat(scratch[at]),y=asfloat(scratch[at+1]),z=asfloat(scratch[at+2]);
            even=pairOf(x.xyz,float3(x.w,y.xy));
            odd=pairOf(float3(y.zw,z.x),z.yzw);
        }
        // PxSpatialMatrix multiplies columns in order, including the full
        // lower-right block. Rounded columns need not be exactly symmetric.
        result=accumulate(result,even,j==0?impulse.top.x:j==1?impulse.top.z:impulse.bottom.y);
        result=accumulate(result,odd,j==0?impulse.top.y:j==1?impulse.bottom.x:impulse.bottom.z);
    }
    return pairOf(-result.top,-result.bottom);
}

Pair evaluate(uint i,uint first,Pair unit)
{
    Link l=links[i];
    float3 r=l.rw.xyz;
    if(p.local!=0) r=read3(velocityBase(i)+2);
    Pair impulse=pairOf(-unit.top,-unit.bottom);
    float3 q=0;
    [unroll] for(uint k=0;k<3;++k)
    {
        if(k<l.dofs)
        {
            uint j=l.dof+k;
            q[k]=project(axis(j),unit);
            impulse=accumulate(impulse,readPair(projectionBase(j)+2),q[k]);
        }
    }
    impulse.bottom+=orderedCross(r,impulse.top);
    Pair v=parentVelocity(l.parent,first,impulse);
    // Translate the parent velocity by -r. Round the negative product
    // first, matching the order used for the six unit responses.
    v.bottom+=orderedCross(-r,v.top);
    float3 rhs=0;
    [unroll] for(uint k=0;k<3;++k)
        if(k<l.dofs) rhs[k]=q[k]-project(readPair(projectionBase(l.dof+k)),v);
    [unroll] for(uint k=0;k<3;++k)
    {
        if(k<l.dofs)
        {
            uint j=l.dof+k;
            v=accumulate(v,axis(j),inner(read3(projectionBase(j)+4),rhs));
        }
    }
    return v;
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
