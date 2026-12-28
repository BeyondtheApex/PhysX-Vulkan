// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneRead.h"

namespace physx { namespace vk {
struct JointStream;

// Bind the previous solve's packed D6 inputs and report arena only on
// demand. The scene joins the last read before reusing either buffer.
class SceneD6Read final
{
    struct Params
    {
        PxU32 capacity,d6,jobs,input;
        PxU32 reports,count,indices,force;
        PxU32 torque,status,width,stage;
        float invDt;
        PxU32 linked,lanes;
    };
    PxArray<PxU64> tags;
    PxU64 serial=0;
    PxU64 ownerVersion=1,frameVersion=1;
    Params frames[2]={};
    struct Pass final : SceneReadPass
    {
        PxU64 owners=0,frame=0;
        VkDescriptorSet extra[3]={};
        explicit Pass(Context& context) : SceneReadPass(context) {}
        bool init();
        bool record(const SceneD6Read&,const PxVulkanD6Read&,const Buffer* const*,const Buffer* const*,PxU32,PxU32,VkCommandBuffer*);
    };
    SceneReadQueue<Pass> queue;
public:
    // Only commit after the entire batch completed. The independent
    // contact request may reject the batch after D6 recording.
    struct Deferred
    {
        VkCommandBuffer command=VK_NULL_HANDLE;
        Pass* slot=nullptr;
    };
    void commit(const Deferred& deferred)
    {
        deferred.slot->owners=ownerVersion;
        deferred.slot->frame=frameVersion;
    }
    explicit SceneD6Read(Context& context) : queue(context) {}
    void retireAll() { queue.retireAll(); }
    bool wait() { return queue.wait(); }
    bool setOwner(PxU32 id,bool live);
    const PxArray<PxU64>& owners() const { return tags; }
    bool nextFrame();
    void publish(const JointStream& stream,PxU64 reportBase,float invDt,PxU32 linkLanes=0);
    bool submit(const PxVulkanD6Read&,const Buffer& jobs,const Buffer& reports,
                const Buffer& linkJobs,const Buffer& linkReports,Deferred* deferred=nullptr);
};
} }
