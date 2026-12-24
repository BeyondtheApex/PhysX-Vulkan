// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanParticleBuffer.h"
#include "PxParticleSystemFlag.h"

namespace physx
{
namespace vk { class Neighborhood; }

// All buffers are STORAGE_BUFFERs on the same context, starting at byte zero.
// Record one build per provider, one generation per generator in flight.
// Do not reconfigure, record again, release objects or change input storage
// before the submission completes. Use a separate instance per concurrent
// stream or registered system. The application owns command submission.
class PxVulkanParticleNeighborhoodProvider
{
    friend class vk::Neighborhood;
    PxVulkanParticleNeighborhoodProvider()=default;
    PxVulkanParticleNeighborhoodProvider(const PxVulkanParticleNeighborhoodProvider&)=delete;
    PxVulkanParticleNeighborhoodProvider& operator=(const PxVulkanParticleNeighborhoodProvider&)=delete;
protected:
    virtual ~PxVulkanParticleNeighborhoodProvider() {}
public:
    // Positions: PxVec4. Phases and active indices: PxU32. With active
    // indices the position and phase buffers must hold getMaxParticles()
    // entries. Indices must be distinct and less than that capacity.
    virtual bool buildNeighborhood(VkBuffer positions,PxU32 numParticles,VkCommandBuffer cmd,
        VkBuffer phases=VK_NULL_HANDLE,PxU32 validPhaseMask=PxParticlePhaseFlag::eParticlePhaseFluid,
        VkBuffer activeIndices=VK_NULL_HANDLE)=0;
    virtual PxU32 getMaxParticles() const=0;
    virtual bool setMaxParticles(PxU32 maxParticles)=0;
    virtual PxU32 getMaxGridCells() const=0;
    virtual PxReal getCellSize() const=0;
    virtual bool setCellProperties(PxU32 maxGridCells,PxReal cellSize)=0;
    enum Status : PxU32
    {
        eINVALID_INDEX=1, eINVALID_COORDINATE=2, eGRID_OVERFLOW=4
    };
    // Read only after fence completion. Discard all results on nonzero
    // status. After overflow the count reports the required capacity.
    virtual PxU32 getStatus() const=0;
    virtual PxU32 getNumGridCellsInUse() const=0;
    virtual void release()=0;
};

// The CUDA factory doubles its argument internally. Pass the same argument
// here. setCellProperties takes the actual cell size on both backends.
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanParticleNeighborhoodProvider* PxCreateVulkanParticleNeighborhoodProvider(
    PxVulkanContext& context,PxU32 maxParticles,PxReal particleContactOffset,PxU32 maxGridCells=262144);

// Register directly as a post-solve callback or call generate explicitly.
// Only live slots are written. No retained CUDA pointers or stream handles.
class PxVulkanSmoothedPositionGenerator : public PxVulkanParticleSystemCallback
{
public:
    virtual bool generateSmoothedPositions(const PxVulkanParticleSystemViews&,VkCommandBuffer cmd)=0;
    // Build the provider first, using the same positions. The provider
    // must remain alive until smoothing completes. Only active indices
    // are written. Phase-excluded particles pass through unchanged.
    virtual bool generateSmoothedPositions(VkBuffer positions,PxVulkanParticleNeighborhoodProvider& provider,
        PxU32 numParticles,PxReal particleContactOffset,VkCommandBuffer cmd)=0;

    // Host mode uses a persistently mapped SDK-owned buffer. Read it after
    // successful fetch or fence completion. Resizing or switching buffers
    // invalidates the returned pointer. Device mode borrows a distinct
    // non-aliasing output buffer of at least maxParticles PxVec4 entries.
    virtual bool setResultBufferHost()=0;
    virtual const PxVec4* getSmoothedPositionsHost() const=0;
    virtual bool setResultBufferDevice(VkBuffer buffer,PxU32 capacity)=0;
    virtual VkBuffer getSmoothedPositionsDeviceBuffer() const=0;
    virtual bool setSmoothing(PxReal strength)=0;
    virtual PxU32 getMaxParticles() const=0;
    virtual bool setMaxParticles(PxU32 maxParticles)=0;
    // As in PxSmoothedPositionGenerator these are caller-visible flags.
    // The default CUDA callback and explicit generation ignore the flag.
    virtual void setEnabled(bool enabled)=0;
    virtual bool isEnabled() const=0;
    virtual void release()=0;
};

PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanSmoothedPositionGenerator* PxCreateVulkanSmoothedPositionGenerator(
    PxVulkanContext& context,PxU32 maxParticles,PxReal smoothingStrength=0.5f);
}
