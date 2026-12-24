// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanContext.h"
#include "PxDeformableVolume.h"
#include <vulkan/vulkan.h>

namespace physx
{
// Replaces PxPhysics::createDeformableVolume(cudaManager). The actor
// retains its context, exclusive shape, simulation mesh and auxiliary data.
PX_C_EXPORT PX_PHYSX_CORE_API PxDeformableVolume* PxCreateVulkanDeformableVolume(
    PxPhysics& physics,PxVulkanContext& context);

// Borrowed context and storage/transfer ranges. Each range is a contiguous
// array of PxVec4. Use one field per call. A missing attachment or invalid
// field returns false and clears the range. The range expires on detach.
// Complete external work before detaching, releasing or starting simulation.
// After external writes call volume.markDirty with the modified fields.
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanContext* PxGetVulkanVolumeContext(PxDeformableVolume& volume);
PX_C_EXPORT PX_PHYSX_CORE_API bool PxGetVulkanVolumeBuffer(
    PxDeformableVolume& volume,PxDeformableVolumeDataFlag::Enum field,VkDescriptorBufferInfo& range);

// Borrow the last published stress tensors after fetchResults, with
// eCOMPUTE_STRESS_TENSOR enabled. Read-only packed PxMat33 values in
// collision mesh GPU order, matching the SDK's collision stress kernel.
// Complete external reads before simulate, removal or release. Requery
// after every step. The view is unavailable before a successful result.
// singular is true when a referenced material has Poisson ratio 0.5.
// Such tensors contain NaNs and infinities as in the original kernel.
// The separate collision coefficient remains finite.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxGetVulkanVolumeStressBuffer(
    PxDeformableVolume& volume,VkDescriptorBufferInfo& range,bool& singular);

// Persistent borrowed target range on the actor's device. Supply exactly
// one PxVec4 per simulation vertex, a 16-byte aligned offset and a buffer
// with VK_BUFFER_USAGE_TRANSFER_SRC_BIT. Complete writes before simulate.
// Do not modify or free the data until fetchResults returns. Clear before
// freeing the buffer. A null range or detaching the simulation mesh clears
// the binding. The standard full and partial kinematic flags still apply.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxSetVulkanVolumeKinematicTargets(
    PxDeformableVolume& volume,PxVulkanContext& context,const VkDescriptorBufferInfo* range);

struct PxVulkanVolumeHostData
{
    PxVec4* simPositionInvMass = nullptr;
    PxVec4* simVelocity = nullptr;
    PxVec4* positionInvMass = nullptr;
    PxVec4* restPosition = nullptr;
    PxU32 simulationCount = 0;
    PxU32 collisionCount = 0;
};

// In a Vulkan SDK build pass nullptr as the CUDA manager to
// PxDeformableVolumeExt::allocateAndInitializeHostMirror. Use this to
// release exactly those four allocations before releasing the foundation.
// PxDeformableVolumeExt::copyToDevice with a null stream is synchronous.
PX_C_EXPORT PX_PHYSX_CORE_API void PxFreeVulkanVolumeHostMirror(
    PxVec4*& simPositionInvMass,PxVec4*& simVelocity,PxVec4*& positionInvMass,PxVec4*& restPosition);

// Blocking host transfers. Supply exact vertex counts for the selected
// arrays. Upload marks the written fields dirty. Other fields are untouched.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxUploadVulkanVolumeData(
    PxDeformableVolume& volume,const PxVulkanVolumeHostData& data,PxDeformableVolumeDataFlags fields);
PX_C_EXPORT PX_PHYSX_CORE_API bool PxDownloadVulkanVolumeData(
    PxDeformableVolume& volume,const PxVulkanVolumeHostData& data,PxDeformableVolumeDataFlags fields);
}
