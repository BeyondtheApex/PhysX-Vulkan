// SPDX-License-Identifier: Apache-2.0
#include "SurfaceShell.h"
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
bool SurfaceShell::init()
{
    static const PxU32 code[]={
#include "SurfaceShell.inl"
    };
    return pipeline || create(code,sizeof(code),sizeof(p),4);
}
bool SurfaceShell::prepare(VkCommandBuffer commands,const SurfacePlan& schedule,PxU32 flags,float dt,
                             Buffer& state,Buffer& work,Buffer& status)
{
    const auto& model=schedule.model;
    const PxU32 n=schedule.vertices,pairs=schedule.units,copies=schedule.copies;
    if(&schedule.ctx!=&ctx || !schedule.copies) return false;
    if(!commands || !pipeline || !n || !pairs || !copies || flags>3 || !(dt>0) || !std::isfinite(dt) || !std::isfinite(1.f/dt) ||
       state.size<48ull*n || model.size<112ull*pairs+4ull*n ||
       work.size<96ull*pairs+16ull*copies || status.size<sizeof(PxU32)) return false;
    const Buffer* bindings[]={&state,&model,&work,&status};
    for(PxU32 i=0;i<4;++i)
    {
        const Buffer& b=*bindings[i];
        if(!b.handle || b.size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(PxU32 j=0;j<i;++j) if(b.handle==bindings[j]->handle) return false;
    }
    plan=&schedule;
    next=0;
    target=commands;
    p={n,pairs,copies,flags,0,0,0,0,dt};
    updateBindings(bindings,4);
    barrier(target);
    vkCmdFillBuffer(target,work.handle,0,96ull*pairs+16ull*copies,0);
    return true;
}
bool SurfaceShell::partition(PxU32 end)
{
    if(!plan || next>=plan->ends.size() || plan->ends[next]!=end) return false;
    if(!target || end>p.pairs || end<=p.start+p.count) return false;
    p.start+=p.count;
    p.count=end-p.start;
    ++next;
    dispatch();
    return true;
}
bool SurfaceShell::average()
{
    if(!target || p.start+p.count!=p.pairs) return false;
    p.stage=1;
    p.count=p.n;
    dispatch();
    p.stage=p.start=p.count=next=0;
    return true;
}
void SurfaceShell::dispatch()
{
    const PxU32 groups=(p.count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.row=width*128;
    barrier(target);
    bind(target);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,width,rows,1);
    barrier(target);
}
} }
