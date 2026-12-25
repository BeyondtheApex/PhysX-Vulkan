// SPDX-License-Identifier: Apache-2.0
#include "SurfaceContact.h"
#include <cmath>

namespace physx { namespace vk {
namespace {
void barrier(VkCommandBuffer commands)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(commands,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
}
bool SurfaceContact::init()
{
    static const PxU32 code[]={
#include "SurfaceContact.inl"
    };
    return pipeline || create(code,sizeof(code),sizeof(p),4);
}
bool SurfaceContact::prepare(VkCommandBuffer commands,PxU32 n,float dt,Buffer& state,
                             Buffer& pairs,Buffer& delta,Buffer& status,bool trackPeak)
{
    if(!commands || !pipeline || !status.indirect || !n || !(dt>0) || !std::isfinite(dt) || !std::isfinite(1.f/dt) ||
       state.size<64ull*n || pairs.size<16 || delta.size<scratch(n,0) || status.size<68ull+8ull*n)
        return false;
    const Buffer* bindings[]={&state,&pairs,&delta,&status};
    for(PxU32 i=0;i<4;++i)
    {
        const Buffer& b=*bindings[i];
        if(!b.handle || b.size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(PxU32 j=0;j<i;++j) if(b.handle==bindings[j]->handle) return false;
    }
    const PxU32 groups=(n+127)/128,rows=(groups+65534)/65535;
    slots=PxU32(pairs.size/16);
    workspace=PxU32((delta.size-scratch(n,0))/24);
    const PxU64 peak=scratch(n,workspace);
    if(trackPeak && delta.size<peak+4) return false;
    target=commands;
    p={n,0,0,0,0,128*((groups+rows-1)/rows),dt,trackPeak?PxU32(peak/4):0};
    indirect=status.handle;
    updateBindings(bindings,4);
    barrier(target);
    vkCmdFillBuffer(target,delta.handle,0,scratch(n,0),0);
    if(trackPeak) vkCmdFillBuffer(target,delta.handle,peak,4,0);
    return true;
}
void SurfaceContact::dispatch(PxU32 stage)
{
    p.stage=stage;
    barrier(target);
    bind(target);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    if(stage==0) vkCmdDispatch(target,1,1,1);
    else if(stage!=1) vkCmdDispatch(target,p.row/128,(p.n+p.row-1)/p.row,1);
    else vkCmdDispatchIndirect(target,indirect,56);
    barrier(target);
}
bool SurfaceContact::count(bool edges,PxU32 base,PxU32 capacity)
{
    if(!target || p.stage || base>slots || capacity>slots-base || capacity>workspace) return false;
    p.edge=PxU32(edges);
    p.base=base;
    p.capacity=capacity;
    dispatch(0);
    dispatch(1);
    dispatch(4);
    return true;
}
bool SurfaceContact::solve()
{
    if(!target || p.stage!=4) return false;
    dispatch(2);
    return true;
}
bool SurfaceContact::apply()
{
    if(!target || p.stage!=2) return false;
    dispatch(3);
    p.stage=0;
    return true;
}
} }
