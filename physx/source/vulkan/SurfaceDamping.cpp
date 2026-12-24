// SPDX-License-Identifier: Apache-2.0
#include "SurfaceDamping.h"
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
bool SurfaceDamping::init()
{
    static const PxU32 code[]={
#include "SurfaceDamping.inl"
    };
    return pipeline || create(code,sizeof(code),sizeof(p),4);
}
bool SurfaceDamping::prepare(VkCommandBuffer commands,PxU32 n,PxU32 triangles,PxU32 pairs,float dt,
                             Buffer& state,const Buffer& model,Buffer& delta,Buffer& status)
{
    if(!commands || !pipeline || !n || !triangles || !(dt>0) || !std::isfinite(dt) ||
       state.size<32ull*n || model.size<32ull*(PxU64(triangles)+pairs) ||
       delta.size<16ull*n || status.size<sizeof(PxU32)) return false;
    const Buffer* bindings[]={&state,&model,&delta,&status};
    for(PxU32 i=0;i<4;++i)
    {
        const Buffer& b=*bindings[i];
        if(!b.handle || b.size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(PxU32 j=0;j<i;++j) if(b.handle==bindings[j]->handle) return false;
    }
    target=commands;
    p={n,triangles,pairs,0,0,dt};
    updateBindings(bindings,4);
    barrier(target);
    vkCmdFillBuffer(target,delta.handle,0,16ull*n,0);
    return true;
}
void SurfaceDamping::dispatch(PxU32 count)
{
    if(count)
    {
        const PxU32 groups=(count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
        p.row=width*128;
        barrier(target);
        bind(target);
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,width,rows,1);
        barrier(target);
    }
    ++p.stage;
}
bool SurfaceDamping::plane()
{
    if(!target || p.stage!=0) return false;
    dispatch(p.tris);
    return true;
}
bool SurfaceDamping::bend()
{
    if(!target || p.stage!=1) return false;
    dispatch(p.pairs);
    return true;
}
bool SurfaceDamping::apply()
{
    if(!target || p.stage!=2) return false;
    dispatch(p.n);
    // apply clears every delta. The next TGS substep reuses the same bindings.
    p.stage=0;
    return true;
}
} }
