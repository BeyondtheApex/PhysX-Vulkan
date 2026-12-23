// SPDX-License-Identifier: Apache-2.0
#include "ForceThreshold.h"

namespace physx { namespace vk {
bool ForceThreshold::init()
{
    static const PxU32 code[] = {
#include "ForceThreshold.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4);
}

bool ForceThreshold::record(VkCommandBuffer target,const ThresholdStream& s)
{
    if(!s.jobs) return true;
    const Buffer* buffers[]={&s.scene,&s.source,&s.cache,&s.scratch,&s.packet};
    for(PxU32 i=0;i<5;i++)
    {
        if(!buffers[i]->handle || buffers[i]->size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(PxU32 j=0;j<i;j++) if(buffers[i]->handle==buffers[j]->handle) return false;
    }
    if(!s.packet.mapped || s.jobs>s.entries || s.jobs>s.managers || !s.bodies || (s.compact?s.capacity!=0:s.capacity<s.bodies-1) ||
       !(s.dt>0) || !PxIsFinite(s.dt) || s.forceOffset%4 || s.forceOffset>s.cache.size ||
       VkDeviceSize(s.forceCount)*4>s.cache.size-s.forceOffset ||
       s.scene.size<FrameStream::bytes(s.capacity,s.bodies) ||
       s.source.size<(s.compact?0:VkDeviceSize(s.bodies)*sizeof(TgsPrepBody))+VkDeviceSize(s.entries)*sizeof(TgsManifold) ||
       s.scratch.size<s.scratchBytes(s.jobs) || s.packet.size<s.packetBytes(s.jobs)) return false;

    updateBindings(buffers,4);
    bind(target);
    const auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,copy=VK_PIPELINE_STAGE_TRANSFER_BIT;
    auto barrier=[&](VkPipelineStageFlags from,VkAccessFlags writes,VkPipelineStageFlags to,VkAccessFlags reads)
    {
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=writes;
        b.dstAccessMask=reads;
        vkCmdPipelineBarrier(target,from,to,0,1,&b,0,NULL,0,NULL);
    };
    // The first vector is the status and compact event count, followed by
    // two vectors per result, the job array, and two alternating sort runs.
    vkCmdFillBuffer(target,s.scratch.handle,0,16,0);
    const VkBufferCopy upload={0,s.packetBytes(s.jobs),VkDeviceSize(s.jobs)*sizeof(ThresholdJob)};
    vkCmdCopyBuffer(target,s.packet.handle,s.scratch.handle,1,&upload);
    const auto rw=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    barrier(copy|compute,VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT,compute,rw);

    const PxU32 groups=(s.jobs+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    Params p={s.capacity*17,s.bodies,s.entries,s.managers,s.jobs,PxU32(s.forceOffset/4),s.forceCount,
              width*128,0,1+4*s.jobs,1+3*s.jobs,128,s.dt,s.compact?0u:s.bodies*8};
    auto dispatch=[&]()
    {
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,width,rows,1);
    };
    dispatch();
    for(p.stage=1;p.run<s.jobs;p.run*=2)
    {
        barrier(compute,VK_ACCESS_SHADER_WRITE_BIT,compute,rw);
        PxSwap(p.src,p.dst);
        dispatch();
    }
    barrier(compute,VK_ACCESS_SHADER_WRITE_BIT,compute,rw);
    p.stage=2;
    p.src=p.dst;
    dispatch();
    barrier(compute,VK_ACCESS_SHADER_WRITE_BIT,copy,VK_ACCESS_TRANSFER_READ_BIT);
    const VkBufferCopy download={0,0,s.packetBytes(s.jobs)};
    vkCmdCopyBuffer(target,s.scratch.handle,s.packet.handle,1,&download);
    barrier(copy,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
    return true;
}
} }
