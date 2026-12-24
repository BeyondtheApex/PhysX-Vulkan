// SPDX-License-Identifier: Apache-2.0
#include "VolumeIsland.h"

namespace physx { namespace vk {
namespace {
void visible(VkCommandBuffer target)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
}
void VolumeIsland::dispatch(PxU32 stage)
{
    const PxU32 groups=(p.total+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.width=128*width;
    p.stage=stage;
    visible(target);
    bind(target,stage?iteration:set);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,width,rows,1);
    visible(target);
}

bool VolumeIsland::prepare(TgsBodies& solver)
{
    const auto& input=solver.island;
    const auto& info=solver.params;
    if(!solver.hasFrame || !solver.cmd || &ctx!=&solver.ctx || !input.capacity || info.total<=info.start) return false;
    const PxU64 bytes=16*(PxU64(input.capacity)+10ull*info.total);
    if(bytes>ctx.properties.limits.maxStorageBufferRange) return false;
    if(table.size<bytes || !table.handle)
    {
        Buffer next;
        if(!next.create(ctx,bytes,false)) return false;
        table.destroy(device);
        table=next;
    }
    static const PxU32 code[]={
#include "VolumeIsland.inl"
    };
    if(!pipeline && !create(code,sizeof(code),sizeof(Push),4,&iteration,1)) return false;
    const Buffer* setup[]={&table,&input.scene,&input.frames,&input.status};
    const Buffer* update[]={&table,&input.bodies,&input.velocities,&input.status};
    updateBindings(setup,4);
    updateBindings(update,4,iteration);
    p={info.total,info.start,input.capacity,info.outputBase,info.pgs,0,0};
    target=solver.cmd;
    visible(target);
    vkCmdFillBuffer(target,table.handle,0,bytes,0);
    dispatch(0);
    return true;
}
} }
