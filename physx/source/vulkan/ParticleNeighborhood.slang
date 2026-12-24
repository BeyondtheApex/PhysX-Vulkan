// SPDX-License-Identifier: Apache-2.0
// Sparse point grid. Store complete signed cell coordinates instead of a
// 10-bit hash per axis. Each merge lane ranks one entry in its sibling run.
// The source index breaks ties, independent of workgroup scheduling.
struct Push
{
    uint n,capacity,width,flags,mask,limit,stage,run,src,dst;
    float cell;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<float4> positions;
[[vk::binding(1,0)]] StructuredBuffer<uint> phases;
[[vk::binding(2,0)]] StructuredBuffer<uint> active;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> grid;

int4 readCell(uint i)
{
    uint a=p.src+4*i;
    return asint(uint4(grid[a],grid[a+1],grid[a+2],grid[a+3]));
}

void writeCell(uint i,int4 v)
{
    uint a=p.dst+4*i;
    grid[a]=asuint(v.x); grid[a+1]=asuint(v.y);
    grid[a+2]=asuint(v.z); grid[a+3]=asuint(v.w);
}

bool before(int4 a,int4 b)
{
    if(a.z!=b.z) return a.z<b.z;
    if(a.y!=b.y) return a.y<b.y;
    if(a.x!=b.x) return a.x<b.x;
    return a.w<b.w;
}

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+id.y*p.width;
    if(i>=p.n) return;
    uint old;
    if(p.stage==0)
    {
        uint j=i;
        if((p.flags&2)!=0)
        {
            j=active[i];
            if(j>=p.capacity) { InterlockedOr(grid[0],1,old); return; }
            // The second bank doubles as a uniqueness bitmap during init.
            InterlockedOr(grid[p.src+(j>>5)],1u<<(j&31),old);
            if((old&(1u<<(j&31)))!=0) { InterlockedOr(grid[0],1,old); return; }
        }
        if((p.flags&1)!=0 && (phases[j]&p.mask)==0)
        {
            writeCell(i,int4(0,0,0x7fffffff,int(j)));
            return;
        }
        float3 q=floor(positions[j].xyz/p.cell);
        if(!all(isfinite(q)) || any(abs(q)>=2147483648.0f))
        {
            InterlockedOr(grid[0],2,old);
            return;
        }
        writeCell(i,int4(int3(q),int(j)));
        return;
    }
    if(p.stage==1)
    {
        if(grid[0]!=0) return;
        int4 key=readCell(i);
        uint begin=(i&~(p.run-1))^p.run;
        uint lo=begin,hi=min(begin+p.run,p.n);
        while(lo<hi)
        {
            uint mid=(lo+hi)>>1;
            if(before(readCell(mid),key)) lo=mid+1;
            else hi=mid;
        }
        uint index=(i&~p.run)+(lo-begin);
        writeCell(index,key);
        return;
    }
    if(p.stage==2)
    {
        if(grid[0]!=0) return;
        int3 key=readCell(i).xyz;
        if(key.z==0x7fffffff || (i>0 && all(readCell(i-1).xyz==key))) return;
        InterlockedAdd(grid[1],1,old);
        return;
    }
    if(i==0 && grid[1]>p.limit) InterlockedOr(grid[0],4,old);
}
