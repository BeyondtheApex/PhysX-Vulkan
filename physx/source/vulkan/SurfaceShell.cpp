// SPDX-License-Identifier: Apache-2.0
#include "SurfaceShell.h"
#include <cmath>
#include <cstddef>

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
bool SurfaceShell::init(const SurfacePlan* schedule)
{
    static const PxU32 code[]={
#include "SurfaceShell.inl"
    };
    static const PxU32 small[]={
#include "SurfaceShellLocal.inl"
    };
    if(pipeline) return !local || schedule==plan;
    // The prepared topology is immutable. A single workgroup owns every
    // partition if each fits in its lanes and all widths fit in 3 words.
    local=schedule && schedule->vertices<=512 && schedule->copies &&
          schedule->ends.size() && schedule->ends.size()<=12;
    if(local)
    {
        PxU32 first=0;
        p={};
        for(PxU32 i=0;i<schedule->ends.size();++i)
        {
            const PxU32 width=schedule->ends[i]-first;
            if(width>128) { local=false; break; }
            p.widths[i/4]|=width<<(8*(i%4));
            first=schedule->ends[i];
        }
        if(local)
        {
            plan=schedule;
            return create(small,sizeof(small),sizeof(p),4);
        }
    }
    return create(code,sizeof(code),offsetof(Push,widths),4);
}
bool SurfaceShell::prepare(VkCommandBuffer commands,const SurfacePlan& schedule,PxU32 flags,float dt,
                             Buffer& state,Buffer& work,Buffer& status)
{
    const auto& model=schedule.model;
    const PxU32 n=schedule.vertices,pairs=schedule.units,copies=schedule.copies;
    if(&schedule.ctx!=&ctx || !schedule.copies || (local && plan!=&schedule)) return false;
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
    p.n=n; p.pairs=pairs; p.copies=copies; p.flags=flags; p.dt=dt;
    p.start=p.count=p.row=p.stage=0;
    updateBindings(bindings,4);
    barrier(target);
    vkCmdFillBuffer(target,work.handle,0,96ull*pairs+16ull*copies,0);
    return true;
}
bool SurfaceShell::solve()
{
    if(!plan || !target || p.count || p.start || next) return false;
    if(!local)
    {
        for(auto end:plan->ends) if(!partition(end)) return false;
        return average();
    }
    p.count=plan->ends.size(); // Between 1 and 12, so dispatch exactly one group.
    dispatch();
    p.count=0;
    return true;
}
bool SurfaceShell::partition(PxU32 end)
{
    if(local || !plan || next>=plan->ends.size() || plan->ends[next]!=end) return false;
    if(!target || end>p.pairs || end<=p.start+p.count) return false;
    p.start+=p.count;
    p.count=end-p.start;
    ++next;
    dispatch();
    return true;
}
bool SurfaceShell::average()
{
    if(local || !target || p.start+p.count!=p.pairs) return false;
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
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,local?sizeof(p):offsetof(Push,widths),&p);
    vkCmdDispatch(target,width,rows,1);
    barrier(target);
}
} }
