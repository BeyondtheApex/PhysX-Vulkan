// SPDX-License-Identifier: Apache-2.0
#include "SurfaceMembrane.h"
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
bool SurfaceMembrane::init()
{
    static const PxU32 code[]={
#include "SurfaceMembrane.inl"
    };
    return pipeline || create(code,sizeof(code),sizeof(p),4);
}
bool SurfaceMembrane::prepare(VkCommandBuffer commands,const SurfacePlan& schedule,bool tgs,float dt,
                             Buffer& state,Buffer& multipliers,Buffer& status)
{
    const auto& model=schedule.model;
    const PxU32 n=schedule.vertices,triangles=schedule.units;
    if(&schedule.ctx!=&ctx || schedule.copies) return false;
    if(!commands || !pipeline || !n || !triangles || !(dt>0) || !std::isfinite(dt) || !std::isfinite(1.f/dt) ||
       state.size<48ull*n || model.size<48ull*triangles ||
       multipliers.size<8ull*triangles || status.size<sizeof(PxU32)) return false;
    const Buffer* bindings[]={&state,&model,&multipliers,&status};
    for(PxU32 i=0;i<4;++i)
    {
        const Buffer& b=*bindings[i];
        if(!b.handle || b.size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(PxU32 j=0;j<i;++j) if(b.handle==bindings[j]->handle) return false;
    }
    plan=&schedule;
    next=0;
    target=commands;
    p={n,triangles,0,0,0,PxU32(tgs),dt};
    updateBindings(bindings,4);
    barrier(target);
    vkCmdFillBuffer(target,multipliers.handle,0,8ull*triangles,0);
    return true;
}
bool SurfaceMembrane::partition(PxU32 end)
{
    if(!plan || next>=plan->ends.size() || plan->ends[next]!=end) return false;
    if(!target || end>p.tris || !end) return false;
    const PxU32 start=p.start+p.count;
    if(start!=p.tris && end<=start) return false;
    p.start=start==p.tris?0:start;
    p.count=end-p.start;
    ++next;
    if(next==plan->ends.size()) next=0;
    const PxU32 groups=(p.count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.row=width*128;
    barrier(target);
    bind(target);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,width,rows,1);
    barrier(target);
    return true;
}
} }
