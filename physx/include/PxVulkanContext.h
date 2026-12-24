// SPDX-License-Identifier: Apache-2.0
#ifndef PX_VULKAN_CONTEXT_H
#define PX_VULKAN_CONTEXT_H

#include "PxBroadPhase.h"

namespace physx
{
    class PxFoundation;
    class PxPhysics;
    class PxScene;
    class PxSceneDesc;
    namespace vk { class Context; }

    struct PxVulkanContextDesc
    {
        // Default selects a discrete GPU if available, then any other hardware GPU.
        PxU32 deviceIndex = 0xffffffffu;
        bool enableValidation = false;
    };

    // Created by PxCreateVulkanContext. The foundation must outlive all context references.
    class PxVulkanContext
    {
        friend class vk::Context;
        PxVulkanContext() = default;
        PxVulkanContext(const PxVulkanContext&) = delete;
        PxVulkanContext& operator=(const PxVulkanContext&) = delete;
    public:
        virtual const char* getDeviceName() const = 0;
        virtual void acquireReference() = 0;
        virtual void release() = 0;
    protected:
        virtual ~PxVulkanContext() {}
    };

    PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanContext* PxCreateVulkanContext(
        PxFoundation& foundation, const PxVulkanContextDesc& desc = PxVulkanContextDesc());

    // Explicit context selection without adding fields to PxSceneDesc.
    // With eENABLE_GPU_DYNAMICS the caller may select SAP, MBP, ABP or
    // PABP explicitly. Only the broad phase then runs on the CPU. Direct
    // mode requires eGPU. Device failure never selects a different backend.
    PX_C_EXPORT PX_PHYSX_CORE_API PxScene* PxCreateVulkanScene(
        PxPhysics& physics, const PxSceneDesc& desc, PxVulkanContext& context);

    // Use eGPU with a null CUDA manager. The overload supplies the GPU context separately
    // to keep the original descriptor layout and the CUDA entry point intact.
    PX_C_EXPORT PX_PHYSX_CORE_API PxBroadPhase* PxCreateVulkanBroadPhase(
        const PxBroadPhaseDesc& desc, PxVulkanContext& context);

    PX_INLINE PxBroadPhase* PxCreateBroadPhase(const PxBroadPhaseDesc& desc, PxVulkanContext& context)
    {
        return PxCreateVulkanBroadPhase(desc, context);
    }
}
#endif
