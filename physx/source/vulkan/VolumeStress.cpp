// SPDX-License-Identifier: Apache-2.0
#include "VolumeStress.h"

namespace physx { namespace vk {
void VolumeStress::dispatch()
{
    const PxU32 groups=(p.count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.row=width*128;
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(recording,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
    bind(recording);
    vkCmdPushConstants(recording,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(recording,width,rows,1);
    vkCmdPipelineBarrier(recording,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}

bool VolumeStress::predict(VkCommandBuffer command,PxU32 count,PxU32 vertices,PxU32 offset,
                           const Buffer& input,const Buffer& state,const Buffer& candidate,const Buffer& status)
{
    recording=VK_NULL_HANDLE;
    if(!command || !count || vertices<4 || input.size<inputBytes(count) ||
       candidate.size<outputBytes(count) || status.size<4 || state.size<16*(PxU64(offset)+vertices)) return false;
    const Buffer* bindings[]={&input,&state,&candidate,&status};
    for(PxU32 i=0;i<4;++i)
    {
        const auto& a=*bindings[i];
        if(!a.handle || a.size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(PxU32 j=0;j<i;++j)
            if(a.handle==bindings[j]->handle || (a.memory && a.memory==bindings[j]->memory)) return false;
    }
    static const PxU32 code[]={
#include "VolumeStress.inl"
    };
    if(!pipeline && !create(code,sizeof(code),sizeof(p),4)) return false;
    updateBindings(bindings,4);
    recording=command;
    positions=&state;
    p={count,vertices,offset,0,0};
    dispatch();
    return true;
}

bool VolumeStress::evaluate(PxU32 offset)
{
    if(!recording || positions->size<16*(PxU64(offset)+p.vertices)) return false;
    p.offset=offset;
    p.stage=1;
    dispatch();
    recording=VK_NULL_HANDLE;
    return true;
}
} }
