// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleTransfer.h"
#include "PxVulkanParticleBuffer.h"
#include "ParticleDensity.h"
#include "ParticleBounds.h"
#include "ParticleConstraints.h"

namespace physx { namespace vk {

class ParticleDiffuse;
struct ParticleStep
{
    ParticleGrid grid;
    ParticleFluid fluid;
    ParticleIteration iterations;
    ParticleMotion motion;
    PxU32 maxNeighbors;
    float solidRestOffset;
    const PxU32* groups;      // material index per phase group
    const void* materials;    // PxsPBDMaterialData records in stride order
    const Buffer* boundary;   // optional capacity floats in sorted order
    float contactDistance=0.f; // shape contact distance, separate from particle contact radius
    bool speculative=false;
    PxVulkanParticleSystemViews* views=nullptr;
    PxVulkanParticleSystemCallback* callback=nullptr;
    ParticleDiffuse* diffuse=nullptr;
    // Filtered, device-resident candidates and caller-owned contact streams.
    const ParticlePrimitiveBatch* primitives=nullptr;
    const ParticlePrimitiveBatch* diffusePrimitives=nullptr;
    // ParticleBatch groups entries by body table. Rows and contact
    // streams remain private. Body velocities publish on frame success.
    const ParticleConstraintBatch* constraints=nullptr;
    float shapeRestOffset=.1f;
    bool fullAdvection=false;
    bool reportConstraints=false; // all systems publish status before any advance callback
};

using ParticleEvent=bool (PxVulkanParticleSystemCallback::*)(const PxVulkanParticleSystemViews&,VkCommandBuffer);
void particleEventBarrier(VkCommandBuffer);
bool recordParticleEvent(VkCommandBuffer,PxVulkanParticleSystemCallback&,ParticleEvent,
                         const PxVulkanParticleSystemViews&,const ParticleTransfer*);
PxU32 particleBufferOffset(PxU32 id,PxU32 published);

// Resident self-contact chain. The caller owns the submission and fence.
// Flat attributes and bounds use two generations. Scratch and pipelines can
// be reused after each fence, including when validation rejects a frame.
class ParticleSimulation : public PxUserAllocated
{
    PX_NOCOPY(ParticleSimulation)
    ParticlePredict predict;
    ParticleDensity density;
    ParticleBounds bounds;
    ParticlePrimitives primitives,diffusePrimitives;
    ParticleConstraints constraints;
    ParticleBodyIteration rigid;
    bool publishRigid=false;
    Buffer volumes[2],sceneStatus;
    ParticleStep prepared={};
    VkCommandBuffer recording=VK_NULL_HANDLE;
    bool hasRest=false;
    ParticleTransfer transfers[2];
    Buffer state[2],metadata[2],work,ordered,contacts,fluid,readback;
    PxU32 next=0;
    Buffer retiredOrdered,retiredContacts;
    bool valid=false,pending=false,constrained=false,advanced=false,solved=false;
    bool beginInput=false; // compact writable copy in work, consumed by gather
    bool deferOrder=false; // submit only flat prediction and bounds before broad phase
    friend class ParticleBindings;
    friend class ParticleBatch;
    friend class ParticleIsland;
    friend struct SceneParticles;
    bool stageBodies(VkCommandBuffer);
    void resetBodySums(VkCommandBuffer);
    bool beginConstraints(VkCommandBuffer,const ParticleBodyIteration*,bool last);
    bool iterateConstraints(VkCommandBuffer,PxU32,bool defer=false);
    void applyConstraints(VkCommandBuffer cmd) { density.apply(cmd,prepared.grid); }
    bool endConstraints(VkCommandBuffer);
    bool ensure(Buffer&,PxU64 words,bool host=false,Buffer* retired=nullptr);
public:
    explicit ParticleSimulation(Context& ctx);
    ~ParticleSimulation();
    // Discard the command buffer if recording fails. One frame per system
    // may be in flight. Keep application allocations alive until completion.
    bool record(VkCommandBuffer,const ParticleStep&,const ParticleSlice*,PxU32 num);
    // Split at broad phase. Record all systems, then the shared broad phase,
    // then their solves. On any recording failure discard the command buffer
    // and call complete(false,...) on all systems that were prepared.
    bool prepare(VkCommandBuffer,const ParticleStep&,const ParticleSlice*,PxU32,
                 const ParticleBounds::Leaf*,const ParticleBounds::Input* diffuse=nullptr);
    bool solve(VkCommandBuffer);
    bool constrain(VkCommandBuffer);
    bool advance(VkCommandBuffer);
    bool integrate(VkCommandBuffer);
    bool publish(VkCommandBuffer);
    const Buffer* committedBounds() const
    {
        return valid && committed()->count()?&volumes[next^1]:nullptr;
    }
    // Call after the submission fence or with submitted=false on cancellation.
    // A nonzero GPU status leaves the previous layout and particles committed.
    bool complete(bool submitted,PxU32& status);
    const ParticleTransfer* committed() const { return valid?&transfers[next^1]:nullptr; }
};
} }
