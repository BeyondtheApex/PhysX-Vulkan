// SPDX-License-Identifier: Apache-2.0
#include "ParticleBounds.h"
#include <cmath>

namespace physx { namespace vk {

namespace {
struct Push { PxU32 capacity,tiles,stage,speculative; float scale,distance; };
}

void ParticleBounds::merge(VkCommandBuffer target,const Buffer& state,const Buffer& fluid,
                           const Buffer& shared,const Buffer& scratch)
{
    const Buffer* buffers[]={&state,&fluid,&shared,&scratch};
    updateBindings(buffers,4,alternate[2]);
    repeatMerge(target);
}

void ParticleBounds::repeatMerge(VkCommandBuffer target)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
    const Push p={0,0,4,0,0.f,0.f};
    bind(target,alternate[2]);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,1,1,1);
}

bool ParticleBounds::record(VkCommandBuffer target,const Input& primary,const Input* diffuse,bool tgs,
                            bool speculative,float contactDistance,const Buffer& result,const Leaf* leaf)
{
    const PxU64 limit=ctx.properties.limits.maxStorageBufferRange;
    const PxU32 d=diffuse?diffuse->capacity:0;
    if(!target || !primary.capacity || (diffuse && !d) || !std::isfinite(contactDistance) ||
       contactDistance<0 || result.size<4*words(primary.capacity,d)) return false;
    const Buffer* inputs[9]={&result};
    PxU32 count=1;
    auto add=[&](const Input& src) {
        if(src.state.size<48ull*src.capacity || src.metadata.size<4 || src.work.size<4) return false;
        inputs[count++]=&src.state;
        inputs[count++]=&src.metadata;
        inputs[count++]=&src.work;
        return true;
    };
    if(!add(primary) || (diffuse && !add(*diffuse))) return false;
    if(leaf)
    {
        if(leaf->cache.size<64*(PxU64(leaf->index)+1) || leaf->status.size<4) return false;
        inputs[count++]=&leaf->cache;
        inputs[count++]=&leaf->status;
    }
    for(PxU32 i=0;i<count;++i)
    {
        if(!inputs[i]->handle || inputs[i]->size>limit) return false;
        for(PxU32 j=0;j<i;++j)
            if(inputs[i]->handle==inputs[j]->handle ||
               (inputs[i]->memory && inputs[i]->memory==inputs[j]->memory)) return false;
    }

    static const PxU32 code[]={
#include "ParticleBounds.inl"
    };
    if(!pipeline && !create(code,sizeof(code),sizeof(Push),4,alternate,3)) return false;
    auto prepare=[&](const Input& src,VkDescriptorSet dst){
        const Buffer* buffers[]={&src.state,&src.metadata,&src.work,&result};
        updateBindings(buffers,4,dst);
    };
    prepare(primary,set);
    if(diffuse) prepare(*diffuse,alternate[0]);
    if(leaf)
    {
        const Buffer* buffers[]={&result,&primary.metadata,&leaf->status,&leaf->cache};
        updateBindings(buffers,4,alternate[1]);
    }
    const PxU32 tiles=(PxMax(primary.capacity,d)+1023)/1024;
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
    vkCmdFillBuffer(target,result.handle,0,4,0);
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    for(PxU32 stage=0;stage<(leaf?4u:3u);++stage)
    {
        if(stage==1 && !diffuse) continue;
        const Push p={stage==3?leaf->index:stage==1?d:primary.capacity,tiles,stage,PxU32(speculative),
                      stage==0 && tgs?1.f:.5f,contactDistance};
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        bind(target,stage==3?alternate[1]:stage==1?alternate[0]:set);
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,stage>=2?1:tiles,1,1);
    }
    return true;
}
} }
