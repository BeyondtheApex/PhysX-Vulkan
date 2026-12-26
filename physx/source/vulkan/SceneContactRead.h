// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneRead.h"

namespace physx { namespace IG { class SimpleIslandManager; } namespace vk {
struct PartitionBucket;

class SceneContactRead final
{
    struct Job
    {
        PxU32 patches,points,forces,friction;
        PxU32 ref0,ref1,counts,flags;
        PxU64 nodes[2],actors[2];
    };
    PxArray<Job> jobs;
    bool hasModified=false;
    PxU64 revision=1;
    struct Pass final : SceneReadPass
    {
        VkDescriptorSet alternate=VK_NULL_HANDLE;
        PxU64 cached=0;
        bool lastIncludeModified=true;
        explicit Pass(Context& context) : SceneReadPass(context) {}
        bool record(const SceneContactRead&,const PxVulkanContactRead&,const Buffer&,const Buffer&,const Buffer&,PxU32);
    };
    SceneReadQueue<Pass> queue;
public:
    explicit SceneContactRead(Context& context) : queue(context) {}
    bool wait() { return queue.wait(); }
    bool nextFrame(PxU32 count);
    void skip(PxU32 index) { jobs[index]={}; }
    void discardImpulses(const Buffer& reports,const Buffer& impulses,const Buffer& modified);
    bool capture(IG::SimpleIslandManager&,const PartitionBucket&,PxU32 index,bool mesh,bool modified,
                 const Buffer& reports,const Buffer& impulses);
    bool submit(const PxVulkanContactRead&,const Buffer& reports,const Buffer& impulses,const Buffer& modified,PxU32 impulseWord);
};
} }
