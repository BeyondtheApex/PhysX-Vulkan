// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxParticleBuffer.h"
#include "PxVulkanContext.h"
#include <vulkan/vulkan.h>

namespace physx
{
class PxPBDParticleSystem;

// Keep the standard PxPBDParticleSystem API. Use Vulkan buffers created
// on the same context and insert the system into a Vulkan dynamics scene.
PX_C_EXPORT PX_PHYSX_CORE_API PxPBDParticleSystem* PxCreateVulkanPBDParticleSystem(
    PxPhysics& physics, PxVulkanContext& context, PxU32 maxNeighborhood=96, PxReal neighborhoodScale=1.01f);

// Borrowed device-local arrays with STORAGE_BUFFER, TRANSFER_SRC and
// TRANSFER_DST usage. Use PxSubmitVulkan on context. Complete application
// submissions before releasing the buffer or its owning PxPhysics. No
// initialization of unused particle slots is implied.
struct PxVulkanParticleViews
{
    PxVulkanContext* context;
    VkBuffer positionInvMass;      // PxVec4[getMaxParticles()]
    VkBuffer velocity;             // PxVec4[getMaxParticles()]
    VkBuffer phase;                // PxU32[getMaxParticles()]
    VkBuffer diffusePositionLife;  // PxVec4[getMaxDiffuseParticles()] or null
    VkBuffer diffuseVelocity;      // PxVec4[getMaxDiffuseParticles()] or null
};

// Keep the base API for counts, flags, parameters, naming and ownership.
// Replace CUDA device pointer access with getVulkanViews(). Invoking a
// legacy pointer accessor reports eINVALID_OPERATION and returns null.
template<class Base>
class PxVulkanParticleStorage : public Base
{
protected:
    explicit PxVulkanParticleStorage(PxType type) : Base(type) {}
public:
    virtual PxVulkanParticleViews getVulkanViews() const = 0;
};

using PxVulkanParticleBuffer = PxVulkanParticleStorage<PxParticleBuffer>;
using PxVulkanParticleAndDiffuseBuffer = PxVulkanParticleStorage<PxParticleAndDiffuseBuffer>;

PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanParticleBuffer* PxCreateVulkanParticleBuffer(
    PxPhysics& physics, PxU32 maxParticles, PxVulkanContext& context);
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanParticleAndDiffuseBuffer* PxCreateVulkanParticleAndDiffuseBuffer(
    PxPhysics& physics, PxU32 maxParticles, PxU32 maxDiffuseParticles, PxVulkanContext& context);
}
