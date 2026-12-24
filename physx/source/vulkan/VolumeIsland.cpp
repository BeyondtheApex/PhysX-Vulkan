// SPDX-License-Identifier: Apache-2.0
#include "VolumeIsland.h"
#include "SceneArticulations.h"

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
void VolumeIsland::dispatch(PxU32 stage,bool particles)
{
    // Stages 6 and 7 merge pending particle impulses into the first
    // rigid contact (2) or attachment (3) propagation, respectively.
    if(trees) linkDispatch(stage+(particles?4:0));
    if(p.total==p.start) return;
    const PxU32 groups=(p.total+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.width=128*width;
    p.stage=stage;
    visible(target);
    bind(target,stage?iteration:set);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,width,rows,1);
    visible(target);
}

void VolumeIsland::linkDispatch(PxU32 stage)
{
    auto params=trees->pass.p;
    params.phase=stage;
    params.firstPatch=p.capacity;
    params.patchCount=p.total;
    const PxU32 n=((stage&3)>=2)?params.trees:params.links;
    const PxU32 groups=(n+63)/64,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    params.rowSize=width*64;
    visible(target);
    linkPass.bind(target);
    vkCmdPushConstants(target,linkPass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(target,width,rows,1);
    visible(target);
}

bool VolumeIsland::snapshot(bool clear,bool sharedVelocity)
{
    // Particle, cloth and volume solvers project against the same
    // articulated velocity snapshot during a nonrigid iteration.
    if(trees && !sharedVelocity && !trees->pass.recordOutputVelocity(target)) return false;
    dispatch(clear?1:4);
    return true;
}

bool VolumeIsland::prepare(TgsBodies& solver,SceneArticulations* links,const Buffer* prescribedStatus,PxU32 capacity)
{
    const auto& input=solver.island;
    const auto& info=solver.params;
    trees=links;
    if(!solver.cmd || &ctx!=&solver.ctx || (trees && (!trees->linkCount() || !trees->pass.p.local ||
       trees->pass.p.setup!=3))) return false;
    if(prescribedStatus)
    {
        // No TgsFrame in a scene with only links and prescribed bodies.
        // Keep slot zero for static bodies, as in the regular solver.
        if(!trees || !capacity || !prescribedStatus->handle) return false;
        p={1,1,capacity,0,PxU32(!trees->schedule.tgs),0,0,1};
    }
    else
    {
        if(!solver.hasFrame || !input.capacity || info.total<=info.start) return false;
        p={info.total,info.start,input.capacity,info.outputBase,info.pgs,0,0,info.total};
    }
    const PxU32 nl=trees?trees->linkCount():0;
    const PxU64 bytes=16*(PxU64(p.capacity)+10ull*p.total+19ull*nl);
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
    if(!prescribedStatus)
    {
        const Buffer* setup[]={&table,&input.scene,&input.frames,&input.status};
        const Buffer* update[]={&table,&input.bodies,&input.velocities,&input.status};
        updateBindings(setup,4);
        updateBindings(update,4,iteration);
    }
    if(trees)
    {
        p.slots+=nl;
        static const PxU32 linkCode[]={
#include "VolumeLinks.inl"
        };
        if(!linkPass.pipeline && !linkPass.create(linkCode,sizeof(linkCode),sizeof(ArticulationInertia::Params),4)) return false;
        const Buffer* rows[]={&table,&trees->buffers[SceneArticulations::Links],
                              prescribedStatus?prescribedStatus:&input.status,&trees->buffers[SceneArticulations::Scratch]};
        linkPass.updateBindings(rows,4);
    }
    target=solver.cmd;
    visible(target);
    vkCmdFillBuffer(target,table.handle,0,bytes,0);
    dispatch(0);
    return true;
}
} }
