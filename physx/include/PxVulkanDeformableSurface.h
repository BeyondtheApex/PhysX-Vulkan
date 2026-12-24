// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanContext.h"
#include "PxDeformableSurface.h"
#include <vulkan/vulkan.h>

namespace physx {
// The returned actor retains its Vulkan context. Attach an exclusive
// deformable surface shape before querying or transferring vertex fields.
PX_C_EXPORT PX_PHYSX_CORE_API PxDeformableSurface* PxCreateVulkanDeformableSurface(
    PxPhysics& physics,PxVulkanContext& context);
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanContext* PxGetVulkanSurfaceContext(PxDeformableSurface& surface);

// Single-field borrowed storage/transfer range of PxVec4 values. Complete
// external work before simulate, detach or release. Call markDirty after
// external writes. The range expires on detach or release.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxGetVulkanSurfaceBuffer(
    PxDeformableSurface& surface,PxDeformableSurfaceDataFlag::Enum field,VkDescriptorBufferInfo& range);

struct PxVulkanSurfaceHostData
{
    PxVec4* positionInvMass=nullptr;
    PxVec4* velocity=nullptr;
    PxVec4* restPosition=nullptr;
    PxU32 count=0;
};
// Synchronous transfers. Provide only selected arrays. Upload also marks
// those fields dirty. A failed download leaves the host arrays unchanged.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxUploadVulkanSurfaceData(
    PxDeformableSurface& surface,const PxVulkanSurfaceHostData& data,PxDeformableSurfaceDataFlags fields);
PX_C_EXPORT PX_PHYSX_CORE_API bool PxDownloadVulkanSurfaceData(
    PxDeformableSurface& surface,const PxVulkanSurfaceHostData& data,PxDeformableSurfaceDataFlags fields);
}
