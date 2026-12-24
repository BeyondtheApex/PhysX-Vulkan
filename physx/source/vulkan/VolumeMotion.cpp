// SPDX-License-Identifier: Apache-2.0
#include "VolumeMotion.h"
#include <cmath>

namespace physx { namespace vk {
namespace {
void volumeBarrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
}

bool VolumeMotion::init()
{
    static const PxU32 code[]={
#include "VolumeMotion.inl"
    };
    return pipeline || create(code,sizeof(code),sizeof(p),4);
}

void VolumeMotion::dispatch(Stage stage,PxU32 count)
{
    const PxU32 groups=(count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.phase=stage;
    p.row=width*128;
    volumeBarrier(target);
    bind(target);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,width,rows,1);
}

bool VolumeMotion::prepare(VkCommandBuffer commands,const VolumeLayout& l,const VolumeTime& t,
                           const Buffer& input,const Buffer& current,const Buffer& candidate,const Buffer& work)
{
    target=VK_NULL_HANDLE;
    const PxU64 limit=ctx.properties.limits.maxStorageBufferRange;
    const PxU64 padded=l.vertices+127ull*(l.bodies-1u);
    if(!commands || !l.bodies || l.vertices/4<l.bodies || l.tets<l.bodies || l.collision<l.bodies ||
       l.jacobi>l.vertices || padded>PX_MAX_U32-128ull*65536 || (t.forcesEachStep && !t.positionIterations) ||
       t.positionIterations>255 || !(t.dt>0) || !std::isfinite(t.dt) || !(t.wakeReset>=0) ||
       !std::isfinite(t.wakeReset) || !(t.velocityScale>=0 && t.velocityScale<=1) ||
       !std::isfinite(t.gx) || !std::isfinite(t.gy) || !std::isfinite(t.gz)) return false;
    const float substep=t.dt/float(t.positionIterations?t.positionIterations:1);
    if(!(substep>0) || !std::isfinite(1.f/substep)) return false;
    const Buffer* data[]={&input,&current,&candidate,&work};
    const PxU64 bytes[]={l.inputBytes(),l.stateBytes(),l.stateBytes(),l.workBytes()};
    for(PxU32 i=0;i<4;++i)
    {
        if(!data[i]->handle || data[i]->size>limit || data[i]->size<bytes[i]) return false;
        for(PxU32 j=0;j<i;++j)
            if(data[i]->handle==data[j]->handle ||
               (data[i]->memory && data[i]->memory==data[j]->memory)) return false;
    }
    if(!init()) return false;
    updateBindings(data,4);
    target=commands;
    ready=false;
    remaining=t.positionIterations;
    p={l,0,0,PxU32(remaining!=0)|(PxU32(t.forcesEachStep)<<1),
       t.gx,t.gy,t.gz,t.dt,substep,1.f/t.dt,t.velocityScale,t.wakeReset};
    volumeBarrier(target);
    vkCmdFillBuffer(target,work.handle,0,l.workBytes(),0);
    dispatch(Headers,l.bodies);
    dispatch(Topology,PxMax(l.tets,l.jacobi));
    dispatch(Predict,PxU32(padded));
    return embed();
}

bool VolumeMotion::step()
{
    if(!target || !remaining || ready) return false;
    --remaining;
    dispatch(Step,p.layout.vertices);
    volumeBarrier(target);
    return true;
}
bool VolumeMotion::applyExternal()
{
    if(!target || ready) return false;
    dispatch(External,p.layout.vertices);
    volumeBarrier(target);
    return true;
}
bool VolumeMotion::applyDeformation()
{
    if(!target || ready) return false;
    if(p.layout.jacobi)
    {
        dispatch(Deformation,p.layout.jacobi);
        volumeBarrier(target);
    }
    return true;
}
bool VolumeMotion::embed()
{
    if(!target || ready) return false;
    dispatch(Embed,p.layout.collision);
    volumeBarrier(target);
    return true;
}
bool VolumeMotion::finalize()
{
    if(!target || ready || remaining || !embed()) return false;
    dispatch(Finalize,p.layout.vertices+127*(p.layout.bodies-1));
    dispatch(Sleep,p.layout.bodies);
    volumeBarrier(target);
    ready=true;
    return true;
}
bool VolumeMotion::commit()
{
    if(!target || !ready) return false;
    dispatch(Commit,PxU32(p.layout.stateBytes()/16));
    volumeBarrier(target);
    target=VK_NULL_HANDLE;
    return true;
}
} }
