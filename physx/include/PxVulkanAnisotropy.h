// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanSmoothing.h"

namespace physx
{
// Register this object as a post-solve callback or record directly in an
// application command buffer. Use one generator per concurrent system or
// command stream and keep it and all its resources unchanged until completion.
// The three outputs are the columns of the Jacobi rotation, with the clamped
// radius in w. The columns are not sorted by length.
class PxVulkanAnisotropyGenerator : public PxVulkanParticleSystemCallback
{
public:
    virtual bool generateAnisotropy(const PxVulkanParticleSystemViews&,VkCommandBuffer cmd)=0;
    // The same positions and active count used to build the neighborhood
    // must be supplied here. Check provider status after submission.
    virtual bool generateAnisotropy(VkBuffer positions,PxVulkanParticleNeighborhoodProvider& provider,
        PxU32 numParticles,PxReal particleContactOffset,VkCommandBuffer cmd)=0;
    // Host mode uses three SDK-owned coherent mapped buffers. Read after
    // successful fetch or fence completion. Resizing or changing output
    // mode invalidates the pointers. Each axis index is zero-based.
    virtual bool setResultBufferHost()=0;
    virtual const PxVec4* getAnisotropyHost(PxU32 axis) const=0;
    // Borrow three non-aliasing STORAGE_BUFFERs on this context. Each
    // must have room for capacity PxVec4 entries at offset zero.
    virtual bool setResultBufferDevice(VkBuffer q1,VkBuffer q2,VkBuffer q3,PxU32 capacity)=0;
    virtual VkBuffer getAnisotropyDeviceBuffer(PxU32 axis) const=0;
    virtual bool setAnisotropyMax(PxReal value)=0;
    virtual bool setAnisotropyMin(PxReal value)=0;
    virtual bool setAnisotropyScale(PxReal value)=0;
    virtual PxU32 getMaxParticles() const=0;
    virtual bool setMaxParticles(PxU32 maxParticles)=0;
    // A caller-managed flag as in PxAnisotropyGenerator. Neither explicit
    // generation nor the standard CUDA callback checks this flag.
    virtual void setEnabled(bool enabled)=0;
    virtual bool isEnabled() const=0;
    virtual void release()=0;
};

PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanAnisotropyGenerator* PxCreateVulkanAnisotropyGenerator(
    PxVulkanContext& context,PxU32 maxParticles,PxReal anisotropyScale=1.f,
    PxReal minAnisotropy=.1f,PxReal maxAnisotropy=2.f);
}
