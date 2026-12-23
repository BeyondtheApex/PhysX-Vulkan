// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanContext.h"
#include "PxDirectGPUAPI.h"
#include <vulkan/vulkan.h>

namespace physx
{
// Borrowed handles, valid while the context is referenced. Create resources
// and command pools on this device and family. Do not destroy these handles
// or submit to the SDK queue directly.
struct PxVulkanDevice
{
    VkInstance instance;
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    PxU32 queueFamily;
};

PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanDevice PxGetVulkanDevice(PxVulkanContext& context);
// Includes Vulkan dynamics scenes created by PxPhysics::createScene.
// Null for other backends. Borrowed for the lifetime of the scene. Acquire
// a reference before retaining the device or any resource beyond that point.
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanContext* PxGetVulkanSceneContext(PxScene& scene);
// Serialized with internal submissions. The application retains ownership
// of command buffers, synchronization objects and resources through completion.
PX_C_EXPORT PX_PHYSX_CORE_API VkResult PxSubmitVulkan(PxVulkanContext& context,
    const VkSubmitInfo& submission, VkFence fence = VK_NULL_HANDLE);

// Each selected output is a tightly packed array in request order. Use the
// original PxRigidDynamicGPUAPIReadType values as indices into offsets.
// eGLOBAL_POSE uses PxTransform. All other fields use PxVec3.
// Indices are PxRigidDynamic::getGPUIndex() values for current scene members.
// Refresh them after removal, including when an island index is recycled.
struct PxVulkanRigidRead
{
    VkBuffer indices = VK_NULL_HANDLE;
    VkDeviceSize indexBytes = 0;
    VkDeviceSize indexOffset = 0;
    VkBuffer data = VK_NULL_HANDLE;
    VkDeviceSize dataBytes = 0;
    VkDeviceSize offsets[5] = { VK_WHOLE_SIZE, VK_WHOLE_SIZE, VK_WHOLE_SIZE, VK_WHOLE_SIZE, VK_WHOLE_SIZE };
    PxU32 count = 0;
    // Optional for blocking reads, required with signal. A separate uint32
    // in data. Zero indicates success. A nonzero status leaves ALL selected
    // arrays unchanged. Bit 24 = unknown index, bit 26 = invalid number.
    VkDeviceSize statusOffset = VK_WHOLE_SIZE;
    VkSemaphore wait = VK_NULL_HANDLE;
    VkSemaphore signal = VK_NULL_HANDLE;
};

// For Vulkan dynamics scenes between steps, under exclusive scene access.
// Use the context returned by PxGetVulkanSceneContext. No CUDA scene flags
// or pointers are required. Both buffers must have STORAGE_BUFFER usage,
// nonoverlapping memory, and explicit byte sizes within maxStorageBufferRange.
// All byte offsets are multiples of four. Unselected fields use VK_WHOLE_SIZE.
// Wait and signal are optional binary semaphores. A wait must have a producer
// already submitted. With signal, true means submitted. Consume status and
// data after waiting for signal, keeping all resources alive until completion.
// Without signal the call waits and returns true only for device success.
// Host argument rejection never submits or consumes a semaphore.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxGetVulkanRigidDynamicData(
    PxScene& scene, PxVulkanContext& context, const PxVulkanRigidRead& request);
}
