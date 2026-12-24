// SPDX-License-Identifier: Apache-2.0
#include "VolumeResponse.h"
#include "foundation/PxMath.h"

namespace physx { namespace vk {
bool VolumeResponse::prepare(VkCommandBuffer target,const Buffer& data,const Buffer& state,const Buffer& work,
                             const Buffer& output,const Push& p)
{
    command=VK_NULL_HANDLE;
    if(!target || !p.n || !p.tets || !p.m || !p.collisionTets || !PxIsFinite(p.rest) || p.tgs>1 ||
       !PxIsFinite(p.dt) || p.dt<=0 || !PxIsFinite(p.bias) || p.bias<0 ||
       data.size<inputBytes(p) || output.size<bufferBytes(p) || state.size<16*(2ull*p.n+p.m) ||
       work.size<16*(1+2ull*p.n)) return false;
    const Buffer* buffers[]={&data,&state,&work,&output};
    for(PxU32 i=0;i<4;++i)
    {
        const auto& a=*buffers[i];
        if(!a.handle || a.size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(PxU32 j=0;j<i;++j)
            if(a.handle==buffers[j]->handle || (a.memory && a.memory==buffers[j]->memory)) return false;
    }
    static const PxU32 code[]={
#include "VolumeResponse.inl"
    };
    if(!pipeline && !create(code,sizeof(code),sizeof(p),4)) return false;
    updateBindings(buffers,4);
    command=target;
    params=p;
    params.stage=0;
    dispatch();
    return true;
}
bool VolumeResponse::solve(bool first)
{
    if(!command) return false;
    params.stage=1;
    params.first=first?1u:0u;
    dispatch();
    return true;
}
void VolumeResponse::dispatch()
{
    const PxU32 count=params.slots?params.slots:params.m;
    const PxU32 groups=(count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    params.row=width*128;
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    const auto sync=[&](){
        vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
    };
    sync();
    bind(command);
    vkCmdPushConstants(command,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(command,width,rows,1);
    sync();
}
} }
