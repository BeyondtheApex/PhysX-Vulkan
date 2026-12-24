// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxParticleBuffer.h"
#include "foundation/PxArray.h"
#include "PxVulkanContext.h"
#include <vulkan/vulkan.h>

namespace physx
{
class PxPBDParticleSystem;

// Keep the standard PxPBDParticleSystem API. Use Vulkan buffers created
// on the same context and insert the system into a Vulkan dynamics scene.
PX_C_EXPORT PX_PHYSX_CORE_API PxPBDParticleSystem* PxCreateVulkanPBDParticleSystem(
    PxPhysics& physics, PxVulkanContext& context, PxU32 maxNeighborhood=96, PxReal neighborhoodScale=1.01f);

// Byte subrange. Bind the whole storage buffer at zero and use offset/4
// as a word index if offset is not descriptor-aligned. Only active entries
// are exposed. Empty ranges must not be used in Vulkan copy commands.
struct PxVulkanParticleRange
{
    VkBuffer buffer;
    VkDeviceSize offset,bytes;
};

// Storage layout of a PBD material record. For a phase group g read the
// record at groupMaterials[g] * materialStride words in materials.
struct PxVulkanPBDMaterialData
{
    PxReal friction,damping,adhesion,gravityScale,adhesionRadiusScale;
    PxU32 flags; // reserved, zero in this SDK
    PxReal viscosity,vorticityConfinement,surfaceTension,cohesion,lift,drag;
    PxReal cflCoefficient,particleFrictionScale,particleAdhesionScale;
};

struct PxVulkanParticleSystemViews
{
    PxPBDParticleSystem* system;
    PxVulkanContext* context;
    PxU32 gpuIndex; // scene-local PxGetVulkanParticleSystemIndex, independent of traversal order
    VkBuffer status; // read-only scene error word at byte zero. Zero means success so far.
    PxU32 nbParticles,maxParticles,maxNeighborhood,nbParticleBuffers;
    PxU32 maxDiffuseParticles;
    PxU32 neighborStride,gridSizeX,gridSizeY,gridSizeZ;
    PxReal gridCellWidth,particleContactOffset,solidRestOffset,fluidRestOffset;
    PxReal particleContactDistance,particleContactDistanceInv,particleContactDistanceSq;
    PxU32 nbGroups,nbMaterials,materialStride; // material stride in 32-bit words
    bool hasState;
    PxVulkanParticleRange positionInvMass,velocity,phase; // float4, float4, uint
    PxVulkanParticleRange sortedPositionInvMass,sortedVelocity,sortedPhase;
    PxVulkanParticleRange unsortedToSorted,sortedToUnsorted; // uint
    // For sorted particle i read only k < neighborCount[i] entries,
    // at neighborIndices[i + k * neighborStride]. Both arrays contain uint.
    PxVulkanParticleRange neighborCount,neighborIndices;
    PxVulkanParticleRange groupMaterials,materials; // uint indices and PxVulkanPBDMaterialData records
    PxU32 getNumCells() const { return gridSizeX*gridSizeY*gridSizeZ; }
};

// Record commands on the simulation worker. All begin calls precede gather,
// all advance calls precede velocity correction and all post calls follow
// writeback. The SDK inserts memory barriers around each call. Synchronize
// commands within each call yourself. Do not submit, end or retain cmd,
// reenter the scene, or retain borrowed ranges. Keep callback, descriptor
// contents and application resources alive through fetchResults. Returning
// false cancels the particle submission and fails simulation. Ignore all
// output on a failed frame. All ranges are read-only except the explicitly
// writable attributes below. Preserve w (inverse mass or velocity metadata).
// On the recording thread, getFlatListStartIndex() switches each system
// from the prior layout to the current one immediately after its onBegin.
// All systems in this scene expose current offsets during onAdvance and
// onPostSolve. Outside callbacks use offsets after fetchResults.
// Do not change topology or indices. Check status on device before indirect access.
class PxVulkanParticleSystemCallback
{
    friend class PxVulkanMultiCallback;
    virtual bool containsCallback(const PxVulkanParticleSystemCallback* candidate) const
    {
        return this==candidate;
    }
public:
    // Last completed state, before applying dirty buffer flags. Without
    // history only input metadata is valid and hasState is false.
    // May update unsorted positions and velocities. A dirty upload or
    // change to buffer membership takes precedence during gather.
    virtual bool onBegin(const PxVulkanParticleSystemViews&, VkCommandBuffer cmd)=0;
    // Live systems only. May update sorted positions and velocities here.
    virtual bool onAdvance(const PxVulkanParticleSystemViews&, VkCommandBuffer cmd)=0;
    // Read completed state, including systems with zero active particles.
    virtual bool onPostSolve(const PxVulkanParticleSystemViews&, VkCommandBuffer cmd)=0;
protected:
    virtual ~PxVulkanParticleSystemCallback() {}
};

// Ordered, non-owning counterpart of PxMultiCallback. The SDK synchronizes
// GPU commands between children. A false result stops dispatch immediately.
// Keep the complete list immutable until all participating scenes finish.
class PxVulkanMultiCallback final : public PxVulkanParticleSystemCallback
{
    using Callback=PxVulkanParticleSystemCallback;
    PxArray<Callback*> mCallbacks;
    bool containsCallback(const Callback* candidate) const override
    {
        if(candidate==this) return true;
        for(auto* child:mCallbacks) if(child->containsCallback(candidate)) return true;
        return false;
    }
public:
    PxVulkanMultiCallback()=default;
    PxVulkanMultiCallback(const PxVulkanMultiCallback&)=delete;
    PxVulkanMultiCallback& operator=(const PxVulkanMultiCallback&)=delete;
    bool addCallback(Callback* child)
    {
        if(!child || child->containsCallback(this) || mCallbacks.find(child)!=mCallbacks.end()) return false;
        return mCallbacks.pushBack(child)!=nullptr;
    }
    bool removeCallback(const Callback* child)
    {
        for(PxU32 i=0;i<mCallbacks.size();++i)
        {
            if(mCallbacks[i]!=child) continue;
            mCallbacks.remove(i);
            return true;
        }
        return false;
    }
    PX_PHYSX_CORE_API bool onBegin(const PxVulkanParticleSystemViews&,VkCommandBuffer) override;
    PX_PHYSX_CORE_API bool onAdvance(const PxVulkanParticleSystemViews&,VkCommandBuffer) override;
    PX_PHYSX_CORE_API bool onPostSolve(const PxVulkanParticleSystemViews&,VkCommandBuffer) override;
};

// Vulkan equivalent of the CUDA Direct GPU particle index. Valid while
// attached to a scene, PX_MAX_U32 otherwise. Refresh on every insertion.
// Removed indices become reusable after the scene ends a simulation step.
PX_C_EXPORT PX_PHYSX_CORE_API PxU32 PxGetVulkanParticleSystemIndex(PxPBDParticleSystem&);

// Register on an idle Vulkan system. Pass nullptr to unregister.
// The legacy setParticleSystemCallback rejects non-null CUDA stream callbacks
// immediately on Vulkan. Passing nullptr there does not clear this registration.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxSetVulkanParticleSystemCallback(
    PxPBDParticleSystem&, PxVulkanParticleSystemCallback*);
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanParticleSystemCallback* PxGetVulkanParticleSystemCallback(
    PxPBDParticleSystem&);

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
