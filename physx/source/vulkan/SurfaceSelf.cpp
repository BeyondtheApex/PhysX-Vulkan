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
    const auto limit=ctx.properties.limits.maxStorageBufferRange;
    if(bytes>limit || 32ull*capacity>limit || 96ull*n>limit || !create(code,sizeof(code),sizeof(p),4) || !response.init() ||
       !tree.create(ctx,bytes,false) || !pairs.create(ctx,32ull*capacity,false) ||
       !delta.create(ctx,16ull*n,false) || !upload.create(ctx,indices+8ull*n,true)) return false;
    std::memcpy(upload.mapped,data.damping.begin(),size_t(indices));
    std::memcpy(static_cast<PxU8*>(upload.mapped)+indices,data.contact.begin(),8ull*n);
    const VkBufferCopy faces={0,0,indices},material={indices,68,8ull*n};
    sync(commands);
    vkCmdCopyBuffer(commands,upload.handle,tree.handle,1,&faces);
    vkCmdCopyBuffer(commands,upload.handle,control.handle,1,&material);
    sync(commands);
    p={n,triangles,capacity,leaves,0,0,0,0,0,0,0,0};
    return true;
}
bool SurfaceSelf::prepare(VkCommandBuffer commands,Buffer& state,Buffer& control,float dt,float offset,float filter)
{
    if(!enabled() || state.size<96ull*p.n || !(offset>=0) || !std::isfinite(2*offset) ||
       !std::isfinite(filter*filter) || !response.prepare(commands,p.n,dt,state,pairs,delta,control)) return false;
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
void SurfaceSelf::update()
{
    for(p.first=p.leaves;p.first;p.first/=2) dispatch(0,p.first);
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
        if(!response.count(false,0,p.capacity) || !response.solve() || !response.apply() ||
           !response.count(true,p.capacity,p.capacity) || !response.solve() || !response.apply()) return false;
    }
    return true;
}
} }
