// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanContext.h"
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

class Context final : public PxVulkanContext, public PxUserAllocated
{
    volatile PxI32 refs = 1;
    PxMutex queueLock;
public:
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties = {};
    VkPhysicalDeviceMemoryProperties memory = {};
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    PxU32 family = 0;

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
    bool create(Context&, VkDeviceSize bytes, bool host, bool indirectDispatch=false, bool preferCached=false);
    void destroy(VkDevice);
};
} }
