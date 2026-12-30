// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "PxVulkanDirectGPUAPI.h"

namespace physx {
class NpScene;
namespace vk {
class SceneBodies;

struct SceneReadBatch
{
    VkCommandBuffer commands[6]={};
    PxU32 count=1;
    const PxVulkanContactRead* contacts=nullptr;
    const VkSemaphore* waits=nullptr;
    PxU32 waitCount=0;
    const PxVulkanD6Read* joints=nullptr;
    VkCommandBuffer prefix=VK_NULL_HANDLE;
    VkSemaphore timeline=VK_NULL_HANDLE;
    uint64_t value=0;
    bool asynchronous=false;
};

class SceneReadPass : public ComputePass
{
    bool pending=false;
protected:
    Buffer packet;
    explicit SceneReadPass(Context& context) : ComputePass(context) {}
    ~SceneReadPass();
    bool reserve(PxU32 required,PxU32 keep);
    bool deferRead(VkCommandBuffer& target);
    bool submitRead(VkSemaphore before,VkSemaphore after,SceneReadBatch* batch=nullptr);
    bool submitAndWait(VkSemaphore before,VkSemaphore after) { return submitRead(before,after) && wait(); }
    bool finishRead(VkSemaphore before,VkSemaphore after);
public:
    bool wait();
    VkResult pollRetirement() const { return pending ? vkGetFenceStatus(device,fence) : VK_SUCCESS; }
};

// Each outstanding request uses private descriptors, packet memory and
// command storage. All slots read the same scene resources on one queue.
// A producer may be waiting for the client to submit the entire batch.
template<class Pass>
class SceneReadQueue
{
    PX_NOCOPY(SceneReadQueue)
    struct Entry : public PxUserAllocated
    {
        Pass pass;
        Entry* next=nullptr;
        explicit Entry(Context& context) : pass(context) {}
    };
    Entry* head=nullptr;
    Entry* tail=nullptr;

    Entry* pop()
    {
        Entry* slot=head;
        head=slot->next;
        slot->next=nullptr;
        if(!head) tail=nullptr;
        return slot;
    }

public:
    Context& ctx;
    explicit SceneReadQueue(Context& context) : ctx(context) {}
    ~SceneReadQueue()
    {
        // SceneReadPass drains each fence before destroying its packet.
        while(head) { auto* slot=pop(); PX_DELETE(slot); }
    }
    // Exclusive scene access. Invalidate retired element IDs in every
    // snapshot without waiting for its (possibly delayed) producer.
    template<class F> void visit(F f)
    {
        for(Entry* slot=head;slot;slot=slot->next) f(slot->pass);
    }
    // Teardown can release buffers that every outstanding slot reads.
    // Each wait retires its own device work even on an API error. Continue
    // through the tail before allowing the common buffers to be destroyed.
    void retireAll()
    {
        for(Entry* slot=head;slot;slot=slot->next) slot->pass.wait();
    }
    bool wait(bool block=true)
    {
        while(head)
        {
            if(!block)
            {
                const VkResult state=head->pass.pollRetirement();
                if(state==VK_NOT_READY) return false;
                if(!check(state,"query scene read fence")) return false;
            }
            if(!head->pass.wait()) return false;
            if(head==tail) break;
            auto* slot=pop();
            PX_DELETE(slot);
        }
        return true;
    }
    Pass* acquire(Pass** predecessor=nullptr)
    {
        // Poll the front only. Drop surplus storage after a burst.
        Entry* slot=nullptr;
        while(head)
        {
            const VkResult state=head->pass.pollRetirement();
            if(state==VK_NOT_READY) break;
            // Query failure is neither permission to reuse this slot nor
            // a reason to block a producer that may own its dependency.
            if(!check(state,"query scene read fence") || !head->pass.wait())
            {
                PX_DELETE(slot);
                return nullptr;
            }
            PX_DELETE(slot);
            slot=pop();
        }
        if(!slot) slot=PX_NEW(Entry)(ctx);
        if(!slot) return nullptr;
        // Resources retired on the previous slot live until all earlier
        // submissions have completed, even if the slot itself was unused.
        if(predecessor) *predecessor=tail?&tail->pass:nullptr;
        if(tail) tail->next=slot;
        else head=slot;
        tail=slot;
        return &slot->pass;
    }
};

// A queue slot owns at most one pending request. Keep the two programs
// separate so interleaved poses, loads and acceleration reads can reuse
// their descriptors. The compact path is allocated only on first use.
class SceneRigidPass : public SceneReadPass
{
    struct Motion final : SceneReadPass, PxUserAllocated
    {
        explicit Motion(Context& context) : SceneReadPass(context) {}
        template<class R> bool record(const Buffer&,const R&,PxU32 nodes,bool writing,SceneReadBatch* batch);
    };
    Motion* motion=nullptr;
protected:
    explicit SceneRigidPass(Context& context) : SceneReadPass(context) {}
    ~SceneRigidPass() { PX_DELETE(motion); }
    template<class R> bool submitMotion(const Buffer& resident,const R& r,PxU32 nodes,bool writing,SceneReadBatch* batch=nullptr)
    {
        if(!motion) motion=PX_NEW(Motion)(ctx);
        return motion && motion->record(resident,r,nodes,writing,batch);
    }
public:
    VkResult pollRetirement() const
    {
        const VkResult state=motion ? motion->pollRetirement() : VK_SUCCESS;
        return state!=VK_SUCCESS ? state : SceneReadPass::pollRetirement();
    }
    bool wait() { return (!motion || motion->wait()) && SceneReadPass::wait(); }
};

class SceneReadSlot final : public SceneRigidPass
{
    struct Params
    {
        PxU32 nodes,resident,count,indices;
        PxU32 offsets[5],status,rowSize,stage,dense;
    };
    bool snapshot(const NpScene&,const SceneBodies&,const Params&,bool reportsReady);
    bool init();
public:
    explicit SceneReadSlot(Context& context) : SceneRigidPass(context) {}
    bool record(const NpScene&,const SceneBodies&,const PxVulkanRigidRead&,bool reportsReady,PxU32 nodes,SceneReadBatch* batch=nullptr);
};

// A read references the shared resident state and a private snapshot of
// SDK edits. Wait for those readers before replacing the resident storage.
class SceneRead final : public SceneReadQueue<SceneReadSlot>
{
    // A blocking inspection immediately following a signaled publication
    // must not displace its command buffers. Keep one lazy inspection slot.
    // Signaled bursts retain the original queue and retirement policy.
    SceneReadQueue<SceneReadSlot> blocking;
    bool published=false;
public:
    explicit SceneRead(Context& context) : SceneReadQueue(context),blocking(context) {}
    void retireAll()
    {
        SceneReadQueue::retireAll();
        blocking.retireAll();
    }
    bool wait(bool block=true)
    {
        if(!SceneReadQueue::wait(block)) return false;
        published=false;
        return blocking.wait(block);
    }
    bool submit(const NpScene&,const SceneBodies&,const PxVulkanRigidRead&,bool reportsReady,PxU32 nodes,SceneReadBatch* batch=nullptr);
};
} }
