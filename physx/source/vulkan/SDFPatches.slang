// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
struct Params
{
    uint managers,directions,width,capacity;
    uint stage,maxHits;
    float bias;
};
[[vk::push_constant]] ConstantBuffer<Params> pc;
[[vk::binding(0,0)]] StructuredBuffer<uint> status;
[[vk::binding(1,0)]] StructuredBuffer<uint> hits;
[[vk::binding(2,0)]] StructuredBuffer<uint4> descriptors;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> outputData;

uint nearRank(uint i) { return hits[12*i+11]>>3; }
float4 pointAt(uint i)
{
    uint k=i*12+4;
    return asfloat(uint4(hits[k],hits[k+1],hits[k+2],hits[k+3]));
}
float3 normalAt(uint i)
{
    uint k=i*12+8;
    return asfloat(uint3(hits[k],hits[k+1],hits[k+2]));
}
#include "SDFReduction.slangh"
#include "SDFEditReduction.slangh"

uint lowerBound(uint lo,uint hi,uint pair)
{
    while(lo<hi)
    {
        uint mid=(lo+hi)/2;
        if(hits[12*mid+3]<pair) lo=mid+1;
        else hi=mid;
    }
    return lo;
}

uint reduceRange(uint lane,uint lo,uint hi,uint pair,inout uint count)
{
    uint begin=lo;
    while(lo<hi)
    {
        uint batch=nearRank(lo)>>10;
        uint first=lo,end=hi;
        while(lo<end)
        {
            uint mid=(lo+end)/2;
            if((nearRank(mid)>>10)<=batch) lo=mid+1;
            else end=mid;
        }
        if(lo==first || lo-first>1024) return 1024;
        for(uint i=lane;i<1024;i+=32) ids[i]=0xffffffffu;
        GroupMemoryBarrierWithGroupSync();
        bool bad=false;
        for(uint i=first+lane;i<lo;i+=32)
        {
            uint ordinal=nearRank(i);
            if(hits[12*i+3]!=pair || (ordinal>>10)!=batch || (i>begin && nearRank(i-1)>=ordinal) ||
               !all(isfinite(pointAt(i))) || !all(isfinite(normalAt(i)))) bad=true;
        }
        if(voteMask(bad,lane)!=0) return 1024;
        for(uint i=first+lane;i<lo;i+=32) ids[nearRank(i)&1023]=i;
        GroupMemoryBarrierWithGroupSync();
        uint live=0;
        for(uint j=0;j<32;j++) if(ids[lane*32+j]!=0xffffffffu) live|=1u<<j;
        uint error=appendBatch(lane,live,count);
        if(error!=0) return error;
        GroupMemoryBarrierWithGroupSync();
    }
    return 0;
}

uint process(uint lane,uint manager,uint4 frame,out uint first,out uint count)
{
    first=0;
    count=0;
    if(status[0]!=0) return status[0];
    if(status[1]>pc.maxHits || status[1]!=status[3]) return 1024;
    if(frame.x>=pc.directions || frame.y<1 || frame.y>2 || frame.y>pc.directions-frame.x) return 2048;
    uint startDir=0;
    if(manager>0)
    {
        uint4 prev=descriptors[7*pc.directions+4*manager-1];
        startDir=prev.x+prev.y;
    }
    if(frame.x!=startDir || (manager+1==pc.managers && frame.x+frame.y!=pc.directions)) return 2048;
    if((descriptors[5*frame.x+4].x&4)!=0)
    {
        uint total=0,next=0;
        bool bad=false;
        for(uint depth=0;depth<9;depth++)
        {
            uint level=4+12*depth;
            uint start=status[level+7],n=status[level+8];
            if(start!=next || start>status[1] || n>status[1]-start) return 1024;
            next+=n;
            if(n==0) continue;
            if(hits[12*(next-1)+3]>=pc.directions) return 1024;
            uint lo=lowerBound(start,next,frame.x),hi=lowerBound(lo,next,frame.x+frame.y);
            first+=lo-start;
            if(frame.y==2 && depth!=0 && lo!=hi) return 1024;
            if(total+hi-lo<=1024)
            {
                for(uint j=lo+lane;j<hi;j+=32)
                {
                    uint sub=hits[12*j+1];
                    if((sub>>26)!=depth || !all(isfinite(pointAt(j))) || !all(isfinite(normalAt(j))) ||
                       (j>lo && hits[12*j+3]==hits[12*(j-1)+3] && nearRank(j-1)>=nearRank(j))) bad=true;
                    ids[total+(j-lo)]=j;
                }
            }
            total+=hi-lo;
        }
        if(next!=status[1] || voteMask(bad,lane)!=0) return 1024;
        if(total==0) return 0;
        if(total<=1024)
        {
            uint error=editLeaves(lane,total,7*pc.directions+4*manager,count);
            if(error!=512) return error;
            // More than 128 provisional groups can still fit after the
            // streaming reducer coalesces neighbors. Replay all hits.
            count=0;
        }
        GroupMemoryBarrierWithGroupSync();
        first=0;
    }
    uint next=0;
    for(uint depth=0;depth<9;depth++)
    {
        uint level=4+12*depth;
        uint start=status[level+7],n=status[level+8];
        if(start!=next || start>status[1] || n>status[1]-start) return 1024;
        next+=n;
        if(n==0) continue;
        if(hits[12*(next-1)+3]>=pc.directions) return 1024;
        uint lo=lowerBound(start,start+n,frame.x);
        first+=lo-start;
        for(uint d=0;d<frame.y;d++)
        {
            uint hi=lowerBound(lo,start+n,frame.x+d+1);
            uint err=reduceRange(lane,lo,hi,frame.x+d,count);
            if(err!=0) return err;
            lo=hi;
        }
    }
    return next==status[1] ? 0 : 1024;
}

groupshared uint3 sums[32];
void finish(uint lane)
{
    uint3 total=0;
    for(uint i=lane;i<pc.managers;i+=32)
    {
        uint4 row=outputData[1+2*i];
        total.x|=row.w;
        total.yz+=row.yz;
    }
    sums[lane]=total;
    GroupMemoryBarrierWithGroupSync();
    if(lane==0)
    {
        for(uint i=1;i<32;++i)
        {
            total.x|=sums[i].x;
            total.yz+=sums[i].yz;
        }
        outputData[0]=total.x==0 ? uint4(total,pc.managers) : uint4(total.x,0,0,0);
    }
}

[numthreads(32,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    if(pc.stage!=0) { finish(lane); return; }
    uint i=group.x+pc.width*group.y;
    if(i>=pc.managers) return;
    uint frame=7*pc.directions+4*i;
    uint first,count;
    uint error=process(lane,i,descriptors[frame+3],first,count);
    if(pc.capacity==128*pc.managers) first=128*i;
    if(first>pc.capacity || count>pc.capacity-first) error|=512;
    uint points=0;
    if(error==0)
    {
        for(uint j=lane;j<count;j+=32)
        {
            uint dst=1+2*pc.managers+3*(first+j);
            uint n=sizes[j];
            float deepest=asfloat(0x7f7fffffu);
            uint4 indices=0;
            uint2 tail=0;
            for(uint k=0;k<n;++k)
            {
                uint index=retained[j*6+k];
                deepest=min(deepest,pointAt(index).w);
                if(k<4) indices[k]=index;
                else tail[k-4]=index;
            }
            outputData[dst]=asuint(float4(normals[j],deepest));
            outputData[dst+1]=indices;
            outputData[dst+2]=uint4(tail,n,0);
        }
        if(lane==0) for(uint j=0;j<count;++j) points+=sizes[j];
    }
    if(lane==0)
    {
        outputData[1+2*i]=uint4(first,error==0 ? count : 0,points,error);
        outputData[2+2*i]=descriptors[frame+2];
    }
}
