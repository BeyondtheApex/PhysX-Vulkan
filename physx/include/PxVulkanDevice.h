// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanContext.h"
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
// Register under exclusive scene access before simulate or after fetchResults.
// The callback is borrowed until replaced, cleared (nullptr), or scene release.
// One notification per successful step with active actors of the selected
// type. Failed solves and capacity retries do not publish incomplete results.
// Cache actor buffer ranges between steps. On a simulation worker, record
// compute or transfer commands that only read the solved actor data. Do not
// call scene APIs, throw, submit or end cmd. Insert barriers between your
// own commands. The SDK synchronizes entry and exit and waits for completion
// before fetchResults returns. Keep referenced resources alive until then.
class PxVulkanPostSolveCallback
{
public:
    virtual void onPostSolve(VkCommandBuffer cmd) = 0;
    virtual ~PxVulkanPostSolveCallback() {}
};
PX_C_EXPORT PX_PHYSX_CORE_API bool PxSetVulkanSurfacePostSolveCallback(
    PxScene& scene, PxVulkanPostSolveCallback* callback);
PX_C_EXPORT PX_PHYSX_CORE_API bool PxSetVulkanVolumePostSolveCallback(
    PxScene& scene, PxVulkanPostSolveCallback* callback);

// Serialized with internal submissions. The application retains ownership
// of command buffers, synchronization objects and resources through completion.
PX_C_EXPORT PX_PHYSX_CORE_API VkResult PxSubmitVulkan(PxVulkanContext& context,
    const VkSubmitInfo& submission, VkFence fence = VK_NULL_HANDLE);

// Core feature bits used by PhysX interop. A driver may support a feature
// that the application did not enable when creating the logical device.
struct PxVulkanDeviceFeature
{
    enum Enum : PxU32
    {
        eTIMELINE_SEMAPHORE = 1u << 0,   // Vulkan 1.2
        eSYNCHRONIZATION_2 = 1u << 1,    // Vulkan 1.3
        eMAINTENANCE_5 = 1u << 2,        // Vulkan 1.4
        ePUSH_DESCRIPTOR = 1u << 3       // Vulkan 1.4
    };
};

struct PxVulkanDeviceCapabilities
{
    PxU32 apiVersion;  // Minimum of application and physical device versions.
    PxU32 supportedFeatures;
    PxU32 enabledFeatures;
    PxU32 timestampValidBits;
    float timestampPeriod; // Nanoseconds per tick. Check timestampValidBits before use.
};
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanDeviceCapabilities PxGetVulkanDeviceCapabilities(PxVulkanContext& context);

// Optional, cumulative diagnostics for synchronous SDK compute passes.
// Enable on an idle context before creating scene resources. Read snapshots
// after fetchResults and subtract successive totals. No query pool is
// allocated until a profiled pass records commands. External submissions,
// direct API transfers and application allocations are outside this scope.
struct PxVulkanComputeStatistics
{
    PxU64 submissions;       // Completed command buffers with a host fence wait.
    PxU64 timedSubmissions;  // Device timestamps were available for these passes.
    PxU64 gpuNanoseconds;    // Sum of device timestamp intervals.
    PxU64 waitNanoseconds;   // CPU time inside fence waits, summed across threads.
    PxU64 deviceBytes;       // Live device-local allocations by the buffer manager.
    PxU64 peakDeviceBytes;   // High-water mark since enabling collection.
    PxU64 mappedBytes;       // Host-mapped subset, possibly also device-local.
    PxU64 peakMappedBytes;
};
// Enable or disable only when no client is using this context. Toggling
// preserves totals. Buffers created while disabled are never counted.
// Timing is best effort. Unsupported timestamps leave timedSubmissions zero.
PX_C_EXPORT PX_PHYSX_CORE_API void PxSetVulkanComputeStatisticsEnabled(PxVulkanContext&,bool enabled);
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanComputeStatistics PxGetVulkanComputeStatistics(PxVulkanContext&);

// Raw timestamp pairs in the context device clock. Indices are zero based
// in timedSubmissions order (completion order). Copy only the requested
// range. An overwritten or incomplete range fails without partial output.
// No additional GPU work, waits or callbacks are required for collection.
struct PxVulkanComputeInterval
{
    PxU64 beginTicks;
    PxU64 endTicks;
};
PX_C_EXPORT PX_PHYSX_CORE_API bool PxCopyVulkanComputeIntervals(
    PxVulkanContext&, PxU64 first, PxU32 count, PxVulkanComputeInterval* output);

// Optional, bounded transfer of storage and reset compute command pools
// between scenes on ONE context. Begin and End require exclusive context
// access. Before releasing resources retire all external users, including
// commands that consume borrowed GPU views. Every client sharing the context
// must be in the same trust domain. Byte contents are undefined on reuse.
//
// byteLimit caps parked plain VkDeviceMemory, not driver-owned command pool
// storage. commandPoolLimit=0 disables pool reuse. At most 192 allocations
// and 192 pools can be parked. Excess resources are immediately destroyed.
// Begin returns false for zero byteLimit, a pool limit above 192, a nested
// window or allocation failure. End releases leftovers. End without Begin
// does nothing. The last context release also closes an unfinished window.
#define PX_VULKAN_SCENE_REUSE 1
struct PxVulkanSceneReuseStatistics
{
    PxU64 peakBytes;
    PxU64 reusedBytes; // Sum of hits, possibly greater than peakBytes.
    PxU32 retained, reused, missed, discarded;
    PxU32 peakPools, retainedPools, reusedPools, missedPools, discardedPools;
};
PX_C_EXPORT PX_PHYSX_CORE_API bool PxBeginVulkanSceneReuse(PxVulkanContext&,PxU64 byteLimit,
    PxU32 commandPoolLimit=0);
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanSceneReuseStatistics PxEndVulkanSceneReuse(PxVulkanContext&);

// Exclusive context access required. Preserve currently live buffer byte
// counts. Parked memory is tracked only by the reuse statistics above.
PX_C_EXPORT PX_PHYSX_CORE_API void PxResetVulkanComputeStatistics(PxVulkanContext&);

// One shared owner per queue. All host access requiring external queue
// synchronization (including the renderer's own submits) must use the same
// lock. Never call into PhysX with that lock held. Callbacks must not throw.
// Keep the instance, device, queue and owner alive until the last release.
class PxVulkanDeviceOwner
{
public:
    virtual void acquireReference() = 0;
    virtual void release() = 0;
    virtual void lockQueue() = 0;
    virtual void unlockQueue() = 0;
protected:
    virtual ~PxVulkanDeviceOwner() {}
};

// Optional backing store for private non-dedicated compute buffers. The SDK
// creates and destroys the VkBuffer. bind must allocate a disjoint range on
// this device satisfying all supplied requirements, bind it, and return a unique
// non-null token. When host is true, mapping must point at the coherent
// buffer range (at least 16-byte aligned) for its entire lifetime. Otherwise
// leave mapping null. The type mask selects exactly one compatible heap type.
// Every returned token (also on failure) is released after destroying its
// buffer. Do not unmap or free the token elsewhere. Neither callback may
// throw or reenter PhysX. Provide both callbacks or neither. Their state
// must be thread-safe and remain valid for the external owner's lifetime.
// Suballocations bypass the scene reuse cache. Profiling counts the logical
// Vulkan memory requirements, not whole blocks owned by the allocator.
struct PxVulkanBufferAllocator
{
    void* user = nullptr;
    VkResult (*bind)(void* user,VkBuffer buffer,const VkMemoryRequirements& requirements,
                     bool host,void*& token,void*& mapping) = nullptr;
    void (*release)(void* user,void* token) = nullptr;
};

struct PxVulkanExternalDeviceDesc
{
    // Supply matching, live handles and an unprotected compute queue from
    // handles.queueFamily. PhysX never destroys any of the supplied handles.
    PxVulkanDevice handles = {};
    VkQueue queue = VK_NULL_HANDLE;
    PxVulkanDeviceOwner* owner = nullptr;
    PxU32 instanceApiVersion = 0; // VkApplicationInfo::apiVersion, at least 1.2.
    // Declare only core features actually enabled at vkCreateDevice.
    // Omitted bits are unavailable to PhysX even if supported by the GPU.
    PxU32 enabledFeatures = 0;
};

// On success, acquires one owner reference for the lifetime of the context.
// External workloads and buffers remain the application's responsibility.
// Order cross-queue access with semaphores and queue-family transfers as needed.
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanContext* PxCreateVulkanContextFromDevice(
    PxFoundation& foundation, const PxVulkanExternalDeviceDesc& desc);

// Keep the layout and entry point above compatible with pre-allocator
// clients. This entry copies the callbacks, with the lifetime specified by
// PxVulkanBufferAllocator. An empty allocator uses SDK-owned storage.
#define PX_VULKAN_BUFFER_ALLOCATOR 1
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanContext* PxCreateVulkanContextFromDeviceWithAllocator(
    PxFoundation& foundation, const PxVulkanExternalDeviceDesc& desc,
    const PxVulkanBufferAllocator& buffers);

#if defined(VK_VERSION_1_3)
// Returns VK_ERROR_FEATURE_NOT_PRESENT when core synchronization2 is unavailable.
// The submission and fence have the same ownership contract as PxSubmitVulkan.
PX_C_EXPORT PX_PHYSX_CORE_API VkResult PxSubmitVulkan2(PxVulkanContext& context,
    const VkSubmitInfo2& submission, VkFence fence = VK_NULL_HANDLE);
#endif
}
