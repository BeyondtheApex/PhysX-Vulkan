// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneRead.h"
#include "ContactChangeData.h"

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
    // Changes is a completed, immutable packet owned by SceneDynamics.
    // nextFrame() releases this view before any resize or new submission.
    const ContactLocation* dense=nullptr;
    PxU32 frictionBase=0;
    bool ownersIntact=false;
    void expandDense();
    bool hasModified=false;
    PxU64 revision=1;
    struct Pass final : SceneReadPass
    {
        VkDescriptorSet alternate=VK_NULL_HANDLE;
        PxU64 cached=0;
        bool lastIncludeModified=true;
        explicit Pass(Context& context) : SceneReadPass(context) {}
        bool record(const SceneContactRead&,const PxVulkanContactRead&,const Buffer&,const Buffer&,const Buffer&,PxU32,SceneReadBatch*);
    };
    SceneReadQueue<Pass> queue;
public:
    explicit SceneContactRead(Context& context) : queue(context) {}
    void retireAll() { queue.retireAll(); }
    bool wait() { return queue.wait(); }
    bool nextFrame(PxU32 count);
    void skip(PxU32 index) { jobs[index]={}; }
    // During classification preserve the identities, never manager pointers.
    // A rejected provisional capture is overwritten by capture()/skip().
    void stageOwner(PxU32 i,PxU32 a,PxU32 b,PxU64 node0,PxU64 node1,PxU64 actor0,PxU64 actor1)
    {
        auto& j=jobs[i];
        j.ref0=a;
        j.ref1=b;
        j.nodes[0]=node0;
        j.nodes[1]=node1;
        j.actors[0]=actor0;
        j.actors[1]=actor1;
    }
    bool canReuseOwners() const { return ownersIntact; }
    void commitDense(const ContactLocation* map,PxU32 base)
    {
        ownersIntact=true;
        dense=map;
        frictionBase=base;
    }
    void discardImpulses(const Buffer& reports,const Buffer& impulses,const Buffer& modified);
    bool capture(IG::SimpleIslandManager&,const PartitionBucket&,PxU32 index,bool mesh,bool modified,
                 const Buffer& reports,const Buffer& impulses);
    bool submit(const PxVulkanContactRead&,const Buffer& reports,const Buffer& impulses,const Buffer& modified,PxU32 impulseWord,SceneReadBatch* batch=nullptr);
};
} }
