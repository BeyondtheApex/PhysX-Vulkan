// SPDX-License-Identifier: Apache-2.0
#include "SurfaceMotion.h"
#include <initializer_list>
#include <cmath>

namespace physx { namespace vk {
namespace {
void surfaceBarrier(VkCommandBuffer commands)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(commands,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
}

bool SurfaceMotion::init()
{
    static_assert(sizeof(SurfaceTime)==64 && sizeof(SurfaceStatus)==32 && sizeof(Push)==80,"Surface layout");
    static const PxU32 code[]={
#include "SurfaceMotion.inl"
    };
    return pipeline || create(code,sizeof(code),sizeof(p),2);
}

void SurfaceMotion::dispatch(PxU32 stage)
{
    const PxU32 groups=(stage==4 || stage==6)?1:(p.time.n+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.stage=stage;
    p.row=width*128;
    surfaceBarrier(target);
    bind(target);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,width,rows,1);
    surfaceBarrier(target);
}

// Predict the PGS bounds without modifying the per-vertex solver state.
// TGS broad phase reads the last root published by a contact update.
bool SurfaceMotion::sweep(VkCommandBuffer commands,const SurfaceTime& t,Buffer& state,Buffer& control)
{
    if(!commands || !pipeline || (t.flags&SurfaceTime::Tgs) || !t.n || state.size<32ull*t.n || control.size<92ull+8ull*t.n) return false;
    const Buffer* bindings[]={&state,&control};
    updateBindings(bindings,2);
    p={t,0,0,0,t.dt};
    target=commands;
    surfaceBarrier(commands);
    vkCmdFillBuffer(commands,control.handle,0,4,0);
    vkCmdFillBuffer(commands,control.handle,68ull+8ull*t.n,12,PX_MAX_U32);
    vkCmdFillBuffer(commands,control.handle,80ull+8ull*t.n,12,0);
    dispatch(7);
    return true;
}

bool SurfaceMotion::prepare(VkCommandBuffer commands,const SurfaceTime& t,Buffer& state,Buffer& control)
{
    const bool tgs=(t.flags&SurfaceTime::Tgs)!=0;
    if(!commands || !pipeline || !t.n || t.reserved || (t.flags&~31u) || (t.steps!=0)!=tgs ||
       (!tgs && (t.flags&SurfaceTime::EveryStep)) || !state.handle || !control.handle ||
       state.handle==control.handle || state.size<80ull*t.n || control.size<sizeof(SurfaceStatus) ||
       state.size>ctx.properties.limits.maxStorageBufferRange || control.size>ctx.properties.limits.maxStorageBufferRange)
        return false;
    for(float v:{t.damping,t.rest,t.offset,t.settle,t.sleep,t.drag,t.reset})
        if(!std::isfinite(v) || v<0) return false;
    const float step=tgs?t.dt/float(t.steps):t.dt;
    if(!(step>0) || !std::isfinite(step) || !std::isfinite(1.f/step) ||
       !std::isfinite(t.limit) || !std::isfinite(t.gx) || !std::isfinite(t.gy) || !std::isfinite(t.gz)) return false;
    p={t,0,0,0,step};
    target=commands;
    status=control.handle;
    remaining=t.steps;
    pending=false;
    const Buffer* bindings[]={&state,&control};
    updateBindings(bindings,2);
    surfaceBarrier(target);
    vkCmdFillBuffer(target,status,0,12,0);
    dispatch(0);
    return true;
}
bool SurfaceMotion::bounds(PxU32 updates,Buffer& control)
{
    if(!target || control.handle!=status || control.size<56) return false;
    p.forced=updates;
    dispatch(6);
    dispatch(5);
    return true;
}
bool SurfaceMotion::advance(bool forcePairs)
{
    if(!target || !remaining || pending) return false;
    --remaining;
    p.forced=PxU32(forcePairs);
    surfaceBarrier(target);
    vkCmdFillBuffer(target,status,12,4,0);
    dispatch(1);
    pending=true;
    return true;
}
bool SurfaceMotion::updateHistory()
{
    if(!pending) return false;
    dispatch(2);
    pending=false;
    return true;
}
bool SurfaceMotion::finalize()
{
    if(!target || remaining || pending) return false;
    if(p.time.steps)
    {
        surfaceBarrier(target);
        vkCmdFillBuffer(target,status,12,4,0);
    }
    dispatch(3);
    dispatch(4);
    target=VK_NULL_HANDLE;
    return true;
}
} }
