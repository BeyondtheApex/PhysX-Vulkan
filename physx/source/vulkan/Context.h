// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanDevice.h"
#include "foundation/PxAllocator.h"
#include "foundation/PxArray.h"
#include "foundation/PxAtomic.h"
#include "foundation/PxFoundation.h"
#include "foundation/PxMutex.h"
#include "foundation/PxUserAllocated.h"
#include <vulkan/vulkan.h>

namespace physx { namespace vk {

inline bool check(VkResult result, const char* operation)
{
    if(result == VK_SUCCESS)
        return true;
    const bool oom = result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY;
    PxGetFoundation().error(oom ? PxErrorCode::eOUT_OF_MEMORY : PxErrorCode::eINTERNAL_ERROR,
        PX_FL, "Vulkan %s failed (VkResult %d)", operation, int(result));
    return false;
}

// A failed Vulkan call can leave its output undefined. Only publish a
// handle that is valid to unmap, destroy or free on a later rollback.
template<typename T>
inline bool checkedOutput(VkResult result,T& output,const char* operation)
{
    if(result==VK_SUCCESS) return true;
    output=T();
    return check(result,operation);
}

class SceneReuse;

class Context final : public PxVulkanContext, public PxUserAllocated
{
    friend class ComputePass;
    // Only immutable shader state is shared. A pass pins its context, so
    // programs survive scene teardown and the last referencing command.
    struct Program : PxUserAllocated
    {
        Program* next = nullptr;
        PxArray<PxU32> code;
        PxU32 params, buffers;
        VkDescriptorSetLayout descriptors;
        VkPipelineLayout layout;
        VkPipeline pipeline;
    };
    PxMutex programLock;
    Program* programs = nullptr;
    volatile PxI32 refs = 1;
    PxMutex queueLock;
    PxVulkanDeviceOwner* owner = nullptr;
    class QueueGuard
    {
        Context& ctx;
        QueueGuard(const QueueGuard&) = delete;
        QueueGuard& operator=(const QueueGuard&) = delete;
    public:
        explicit QueueGuard(Context& context) : ctx(context)
        {
            if(ctx.owner) ctx.owner->lockQueue();
            else ctx.queueLock.lock();
        }
        ~QueueGuard()
        {
            if(ctx.owner) ctx.owner->unlockQueue();
            else ctx.queueLock.unlock();
        }
    };
#if defined(VK_VERSION_1_3)
    PFN_vkQueueSubmit2 submit2 = nullptr;
#endif
    void queryCapabilities(PxU32 version);
    bool loadFunctions(VkDevice logical);
public:
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties = {};
    VkPhysicalDeviceMemoryProperties memory = {};
    VkDevice device = VK_NULL_HANDLE;
    // One driver-managed cache per context. Default flags provide internal
    // synchronization when unrelated scenes compile pipelines concurrently.
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    bool createPipelineCache();
    VkQueue queue = VK_NULL_HANDLE;
    PxU32 family = 0;

    PxVulkanBufferAllocator buffers={};
    SceneReuse* reuse=nullptr;
    bool retainCommands(VkCommandPool,VkCommandBuffer,VkFence,VkPipeline);
    bool takeCommands(VkCommandPool&,VkCommandBuffer&,VkFence&,VkPipeline);
    bool profiling=false;
    PxMutex statsLock;
    PxVulkanComputeStatistics stats={};
    static constexpr PxU32 intervalCount=128;
    PxVulkanComputeInterval intervals[intervalCount]; // Protected by statsLock.
    PxVulkanDeviceCapabilities capabilities = {};
    bool init(const PxVulkanExternalDeviceDesc&,const PxVulkanBufferAllocator&);
#if defined(VK_VERSION_1_3)
    VkResult submit(const VkSubmitInfo2& info,VkFence done);
#endif
    ~Context() override;
    bool init(const PxVulkanContextDesc&);
    bool submit(VkCommandBuffer cmd, VkFence done);
    VkResult submit(const VkSubmitInfo& info,VkFence done);
    const char* getDeviceName() const override { return properties.deviceName; }
    void acquireReference() override { PxAtomicIncrement(&refs); }
    void release() override { if(!PxAtomicDecrement(&refs)) PX_DELETE_THIS; }
};

struct Buffer
{
    VkBuffer handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = NULL;
    bool indirect=false;
    Context* owner=nullptr;
    VkDeviceSize allocation=0;
    bool local=false;
    bool profiled=false;
    PxU8 memoryType=0xff;
    // A shared VkDeviceMemory handle is not an alias key for disjoint
    // suballocations. Only whole allocations set memory. Views own neither.
    void* token=nullptr;
    bool ownsStorage() const { return memory || token; }
    bool create(Context&, VkDeviceSize bytes, bool host, bool indirectDispatch=false, bool preferCached=false);
    void destroy(VkDevice);
};
} }
