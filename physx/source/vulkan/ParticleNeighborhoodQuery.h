// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanSmoothing.h"
#include "ComputePass.h"

namespace physx { namespace vk {

// Ephemeral, non-owning descriptor ranges. Only construct from a live
// callback or the provider that built this exact point set. The first
// three descriptors are status, positions/metadata and neighbors; the
// fourth is chosen by the consumer. Offsets are uint words. For scene
// views stride==live and the solver owns all indices and counts. Standalone
// views have stride==0 and a sorted int4 cell record per active point.
struct ParticleNeighborhoodQuery
{
    struct Push
    {
        PxU32 n,width,points,phase,original,counts,indices,stride;
        float distance,invDistance,distanceSq,strength;
        PxU32 radius,first,length;
    } params={};
    Buffer status,data,neighbors;
    const PxVulkanParticleSystemViews* scene=nullptr;

    bool init(Context&,PxU32 capacity,const PxVulkanParticleSystemViews&);
    bool init(Context&,PxU32 capacity,VkBuffer positions,PxVulkanParticleNeighborhoodProvider&,
              PxU32 n,float offset);
    bool accepts(VkBuffer output) const;
    void bind(VkCommandBuffer cmd,ComputePass& pass,const Buffer& result) const;
};

inline void particleQueryBarrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
}

template<class Push>
void particleQueryDispatch(VkCommandBuffer cmd,ComputePass& pass,Push& params,PxU32 n)
{
    PX_ASSERT(n);
    const PxU32 blocks=(n+127)/128,rows=(blocks+65534)/65535,width=(blocks+rows-1)/rows;
    params.width=128*width;
    vkCmdPushConstants(cmd,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(cmd,width,rows,1);
    particleQueryBarrier(cmd);
}
} }
