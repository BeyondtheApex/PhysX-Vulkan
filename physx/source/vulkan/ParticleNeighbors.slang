// SPDX-License-Identifier: Apache-2.0
// Consume the sorted grid in CUDA traversal order. One invocation owns a
// particle's entire neighbor column, including entries past the first 32.
struct Push
{
    uint capacity,width,x,y,z,limit,rest;
    float cell,solidRestOffset;
    uint implicitFluidForces;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> grid;
[[vk::binding(1,0)]] StructuredBuffer<uint> metadata;
[[vk::binding(2,0)]] StructuredBuffer<uint> work;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> contacts;

float3 position(uint i)
{
    return asfloat(uint3(grid[4*i],grid[4*i+1],grid[4*i+2]));
}

float3 restPosition(uint i)
{
    uint start=p.rest+4*grid[19*p.capacity+i];
    return asfloat(uint3(metadata[start],metadata[start+1],metadata[start+2]));
}

float distance2(float3 d)
{
    // Match both tests in sm_86 ps_selfCollisionLaunch. Changing
    // the first square can move a neighbor across the inclusive radius.
    precise float yy=d.y*d.y;
    return fma(d.z,d.z,fma(d.x,d.x,yy));
}

[numthreads(128,1,1)]
void main(uint3 id: SV_DispatchThreadID)
{
    uint i=id.x+p.width*id.y;
    uint live=metadata[0];
    if(work[0]!=0 || i>=live) return;
    uint n=p.capacity;
    uint phase=grid[16*n+i];
    bool self=(phase&0x100000)!=0;
    bool filterRest=(phase&0x200000)!=0;
    float3 rest=0.0f;
    if(filterRest) rest=restPosition(i);
    float3 pos=position(i);
    uint3 dims=uint3(p.x,p.y,p.z);
    // The SDK masks each offset cell, not the center. The sorted key
    // cannot recover an unwrapped coordinate for non-power-of-two axes.
    // Prediction validated this position before the stable sort.
    uint3 cell=uint3(int3(floor(pos/p.cell)));
    uint cells=p.x*p.y*p.z;
    uint count=0;
    float radius2=p.cell*p.cell;
    precise float filter2=(2.01f*2.01f)*p.solidRestOffset*p.solidRestOffset;
    for(uint slot=0;slot<27 && count<p.limit;++slot)
    {
        uint3 offset=uint3(slot%3,(slot/3)%3,slot/9);
        uint3 next=(cell+offset-1)&(dims-1);
        uint hash=(next.z*p.y+next.y)*p.x+next.x;
        uint begin=grid[20*n+hash];
        if(begin==0xffffffff) continue;
        uint end=grid[20*n+cells+hash];
        for(uint j=begin;j<end && count<p.limit;++j)
        {
            if(i==j) continue;
            uint other=grid[16*n+j];
            bool same=((phase^other)&0xfffff)==0;
            if(!self && same) continue;
            if(distance2(pos-position(j))>radius2) continue;
            if(filterRest && same)
            {
                if(distance2(restPosition(j)-rest)<=filter2) continue;
            }
            uint dst=count*live+i;
            // Fluid-fluid impulses are identically +0. ParticleSolve
            // materializes them in registers for private tables only.
            if(p.implicitFluidForces==0 || (phase&other&0x400000u)==0)
            {
                contacts[2*dst]=0;
                contacts[2*dst+1]=0;
            }
            contacts[2*n*p.limit+dst]=j;
            ++count;
        }
    }
    contacts[3*n*p.limit+i]=count;
}
