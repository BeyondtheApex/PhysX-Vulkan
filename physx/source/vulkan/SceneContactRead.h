// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneRead.h"

namespace physx { namespace vk {
struct PartitionBucket;

class SceneContactRead final : public SceneReadPass
{
    struct Job
    {
        PxU32 patches,points,forces,friction;
        PxU32 ref0,ref1,counts,flags;
        PxU64 nodes[2],actors[2];
    };
    PxArray<Job> jobs;
    VkDescriptorSet alternate=VK_NULL_HANDLE;
    bool edited=true,hasModified=false,lastIncludeModified=true;
public:
    explicit SceneContactRead(Context& context) : SceneReadPass(context) {}
    bool nextFrame(PxU32 count);
    void skip(PxU32 index) { jobs[index]={}; }
    void discardImpulses(const Buffer& reports,const Buffer& impulses,const Buffer& modified);
    bool capture(const PartitionBucket&,PxU32 index,bool mesh,bool modified,
                 const Buffer& reports,const Buffer& impulses);
    bool submit(const PxVulkanContactRead&,const Buffer& reports,const Buffer& impulses,const Buffer& modified);
};
} }
