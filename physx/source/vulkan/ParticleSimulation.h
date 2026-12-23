// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleTransfer.h"
#include "ParticleDensity.h"

namespace physx { namespace vk {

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
};

// Resident self-contact chain. The caller owns the submission and fence.
// Only flat attributes need two generations. Scratch and pipelines can
// be reused after each fence, including when validation rejects a frame.
class ParticleSimulation : public PxUserAllocated
{
    PX_NOCOPY(ParticleSimulation)
    ParticlePredict predict;
    ParticleDensity density;
    ParticleTransfer transfers[2];
    Buffer state[2],metadata[2],work,ordered,contacts,fluid,readback;
    PxU32 next=0;
    bool valid=false,pending=false;
    bool ensure(Buffer&,PxU64 words,bool host=false);
public:
    explicit ParticleSimulation(Context& ctx);
    ~ParticleSimulation();
    // Discard the command buffer if recording fails. One frame per system
    // may be in flight. Keep application allocations alive until completion.
    bool record(VkCommandBuffer,const ParticleStep&,const ParticleSlice*,PxU32 num);
    // Call after the submission fence or with submitted=false on cancellation.
    // A nonzero GPU status leaves the previous layout and particles committed.
    bool complete(bool submitted,PxU32& status);
    const ParticleTransfer* committed() const { return valid?&transfers[next^1]:nullptr; }
};
} }
