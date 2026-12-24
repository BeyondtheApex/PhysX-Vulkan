// SPDX-License-Identifier: Apache-2.0
// One workgroup owns a packed node. Depth levels are distinct dispatches.
// No subgroup width or inter-workgroup forward progress is assumed.
struct Push
{
    uint vertices,tets,nodes,edges;
    uint offset,first,count,row;
    uint speculative;
    float contact;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> topology;
[[vk::binding(1,0)]] StructuredBuffer<uint4> state;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> boxes;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> work;

groupshared uint lower[3],upper[3];
void fail() { InterlockedOr(work[0].x,0x100000); }
uint key(float x)
{
    uint u=asuint(x);
    return u^((u&0x80000000u)!=0?0xffffffffu:0x80000000u);
}
float value(uint u)
{
    return asfloat(u^((u&0x80000000u)!=0?0x80000000u:0xffffffffu));
}
void merge(float3 lo,float3 hi)
{
    [unroll] for(uint k=0;k<3;++k)
    {
        InterlockedMin(lower[k],key(lo[k]));
        InterlockedMax(upper[k],key(hi[k]));
    }
}
float3 low() { return float3(value(lower[0]),value(lower[1]),value(lower[2])); }
float3 high() { return float3(value(upper[0]),value(upper[1]),value(upper[2])); }
void storeBox(uint at,float3 lo,float3 hi)
{
    boxes[2*at]=uint4(asuint(lo),0);
    boxes[2*at+1]=uint4(asuint(hi),0);
}

[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint index=group.x+group.y*p.row;
    if(index>=p.count) return;
    uint base=4*p.tets;
    uint id=topology[base+p.first+index];
    if(id>=p.nodes) { if(lane==0) fail(); return; }
    uint at=base+p.nodes+2*id;
    uint first=topology[at],count=topology[at+1];
    if(count==0 || count>32 || first>p.edges || count>p.edges-first)
    { if(lane==0) fail(); return; }
    if(lane<3) { lower[lane]=0xffffffffu; upper[lane]=0; }
    GroupMemoryBarrierWithGroupSync();
    uint slot=lane%32;
    uint desc=0;
    if(slot<count) desc=topology[base+3*p.nodes+first+slot];
    if((desc&1)!=0)
    {
        uint begin=desc>>7,size=(desc>>1)&63;
        if(size==0 || size>32 || begin>p.tets || size>p.tets-begin) fail();
        else
        {
            float3 lo=3.402823466e38f,hi=-lo;
            for(uint i=lane/32;i<size;i+=4)
            {
                [unroll] for(uint corner=0;corner<4;++corner)
                {
                    uint v=topology[4*(begin+i)+corner];
                    if(v>=p.vertices) { fail(); continue; }
                    float3 point=asfloat(state[p.offset+v].xyz);
                    if(!all(isfinite(point))) { fail(); continue; }
                    lo=min(point,lo);
                    hi=max(point,hi);
                }
            }
            if(lane/32<size) merge(lo,hi);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // All direct leaf slots in a packed node share their union in the
    // reference traversal. Internal slots retain distinct child bounds.
    float3 lo=low(),hi=high();
    GroupMemoryBarrierWithGroupSync();
    if(lane<count)
    {
        if((desc&1)==0)
        {
            uint child=desc>>11;
            if(child==0 || child>=p.nodes || child==id) fail();
            else
            {
                lo=asfloat(boxes[2*child].xyz);
                hi=asfloat(boxes[2*child+1].xyz);
                if(!all(isfinite(lo)) || !all(isfinite(hi)) || any(lo>hi)) fail();
                else merge(lo,hi);
            }
        }
        storeBox(p.nodes+first+lane,lo,hi);
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane==0)
    {
        float3 minimum=low(),maximum=high();
        if(!all(isfinite(minimum)) || !all(isfinite(maximum)) || any(minimum>maximum)) fail();
        storeBox(id,minimum,maximum);
        if(id==0)
        {
            float distance=p.contact;
            if(p.speculative!=0) distance+=asfloat(state[p.offset+p.vertices].y);
            if(!isfinite(distance) || distance<0) fail();
            uint length,stride;
            work.GetDimensions(length,stride);
            work[length-2]=asuint(float4(minimum,distance));
            work[length-1]=asuint(float4(maximum,distance));
        }
    }
}
