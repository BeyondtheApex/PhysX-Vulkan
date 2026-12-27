// SPDX-License-Identifier: Apache-2.0
#include "SurfaceSelf.h"
#include <cstring>
#include <cmath>
namespace physx { namespace vk {
namespace {
void sync(VkCommandBuffer commands)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(commands,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
}
SurfaceSelf::~SurfaceSelf()
{
    upload.destroy(device);
    tree.destroy(device);
    pairs.destroy(device);
    delta.destroy(device);
}
bool SurfaceSelf::build(VkCommandBuffer commands,PxU32 n,const SurfaceTopology& data,PxU32 capacity,Buffer& control)
{
    const PxU32 triangles=data.triangles;
    if(!commands || !n || !triangles || triangles>(1u<<26) || !capacity || !control.indirect ||
       control.size<68ull+8ull*n || data.contact.size()!=2ull*n) return false;
    PxU32 leaves=1;
    while(leaves<triangles) leaves*=2;
    const PxU64 indices=16ull*triangles,bytes=indices+64ull*leaves;
    static const PxU32 code[]={
#include "SurfaceSelf.inl"
    };
    // Scratch is shared by VT and EE, never live for both. A vertex
    // visits each triangle once, a face pair tests at most nine edges.
    // The public contact budget and both candidate arrays stay intact.
    const PxU64 maxCandidates=PxMax(PxU64(n)*triangles,9ull*triangles*triangles);
    scratchSlots=PxU32(PxMin<PxU64>(maxCandidates,capacity));
    const auto limit=ctx.properties.limits.maxStorageBufferRange;
    if(bytes>limit || 32ull*capacity>limit || 96ull*n>limit || !create(code,sizeof(code),sizeof(p),4) || !response.init() ||
       !tree.create(ctx,bytes,false) ||
       !delta.create(ctx,SurfaceContact::scratch(n,scratchSlots)+4,false) || !upload.create(ctx,indices+8ull*n,true)) return false;
    std::memcpy(upload.mapped,data.damping.begin(),size_t(indices));
    std::memcpy(static_cast<PxU8*>(upload.mapped)+indices,data.contact.begin(),8ull*n);
    const VkBufferCopy faces={0,0,indices},material={indices,68,8ull*n};
    sync(commands);
    vkCmdCopyBuffer(commands,upload.handle,tree.handle,1,&faces);
    vkCmdCopyBuffer(commands,upload.handle,control.handle,1,&material);
    sync(commands);
    p={n,triangles,capacity,leaves,0,0,0,0,0,0,0,0,0};
    return true;
}
bool SurfaceSelf::filters(const Body* bodies,PxU32 count,bool& reset)
{
    if(!enabled()) return true;
    bool changed=revisions.size()!=count;
    for(PxU32 i=0;!changed && i<count;++i) changed=revisions[i]!=bodies[i].revision;
    if(!changed)
    {
        reset|=dirty;
        return true;
    }
    PxArray<Key> next;
    PxArray<PxU64> stamps;
    if(!stamps.resize(count) || !collectSurfacePairs(bodies,count,next)) return false;
    for(PxU32 i=0;i<count;++i) stamps[i]=bodies[i].revision;
    static_assert(sizeof(Key)==8,"Surface filter key");
    // Allocate both candidate lists together with their immutable filter tail.
    // Reserve the full contact capacity before accounting for any filters.
    const PxU64 bytes=32ull*p.capacity+16ull*((next.size()+1ull)/2);
    if(bytes>ctx.properties.limits.maxStorageBufferRange) return false;
    if(bytes>pairs.size)
    {
        Buffer buffer;
        if(!buffer.create(ctx,bytes,false)) return false;
        pairs.destroy(device);
        pairs=buffer;
    }
    if(next.size()!=keys.size() || (!next.empty() && std::memcmp(keys.begin(),next.begin(),8ull*next.size())))
    {
        keys.swap(next);
        p.filters=keys.size();
        dirty=true;
    }
    revisions.swap(stamps);
    reset|=dirty;
    return true;
}
bool SurfaceSelf::prepare(VkCommandBuffer commands,Buffer& state,Buffer& control,float dt,float offset,float filter)
{
    if(!enabled() || state.size<96ull*p.n || !(offset>=0) || !std::isfinite(2*offset) ||
       !std::isfinite(filter*filter) || !response.prepare(commands,p.n,dt,state,pairs,delta,control,true)) return false;
    if(dirty && p.filters)
    {
        sync(commands);
        for(PxU32 i=0;i<p.filters;)
        {
            const PxU32 count=PxMin(8192u,p.filters-i);
            vkCmdUpdateBuffer(commands,pairs.handle,32ull*p.capacity+8ull*i,8ull*count,keys.begin()+i);
            i+=count;
        }
        sync(commands);
    }
    target=commands;
    p.distance=2*offset;
    p.filterSq=filter*filter;
    const Buffer* slots[]={&state,&tree,&pairs,&control};
    updateBindings(slots,4);
    return true;
}
void SurfaceSelf::dispatch(PxU32 stage,PxU32 count)
{
    const PxU32 groups=(count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.stage=stage;
    p.count=count;
    p.row=width*128;
    sync(target);
    bind(target);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,width,rows,1);
    sync(target);
}
void SurfaceSelf::update(bool queryPairs)
{
    for(p.first=p.leaves;p.first;p.first/=2)
    {
        dispatch(0,p.first);
        // Leaf refits validate finite positions even when no pair is eligible.
        if(!queryPairs) return;
    }
    // Fan out vertex queries for a small tree. Keep sparse or very large
    // vertex arrays on the hierarchical path without truncating the grid.
    const bool rows=p.leaves<=128 && p.n<=4*p.tris;
    dispatch(1,rows?p.n*p.leaves:p.n);
    dispatch(2,p.tris);
}
bool SurfaceSelf::solve(PxU32 steps)
{
    for(PxU32 i=0;i<steps;++i)
    {
        if(!response.count(false,0,scratchSlots) || !response.solve() || !response.apply() ||
           !response.count(true,p.capacity,scratchSlots) || !response.solve() || !response.apply()) return false;
    }
    return true;
}
} }
