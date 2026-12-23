// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleBounds.h"
#include "ParticlePredict.h"
#include "PxParticleBuffer.h"

namespace physx { namespace vk {
struct ParticleStep;
struct DiffuseSlice
{
    Buffer positions,velocities;
    PxDiffuseParticleParams params;
    PxU32 source,active,oldCount,limit;
};

// Only the counters needed by getNbActiveDiffuseParticles cross the host
// boundary. Each buffer's two published arrays remain the next GPU input.
class ParticleDiffuse : private ComputePass
{
    ParticlePredict prediction;
    Buffer state,metadata,work,counts;
    PxArray<VkDescriptorSet> outputs;
    PxU32 stride=0,liveCount=0;
    struct Push;
    bool reserve(Buffer&,PxU64 words,bool host=false);
    void dispatch(VkCommandBuffer,Push&,PxU32 stage,PxU32 groups);
public:
    PxArray<DiffuseSlice> slices;
    explicit ParticleDiffuse(Context& context):ComputePass(context),prediction(context) {}
    ~ParticleDiffuse();
    bool gather(VkCommandBuffer,const ParticleGrid&);
    PxU32 active() const { return liveCount; }
    ParticleBounds::Input input() const { return {state,metadata,work,stride}; }
    void solve(VkCommandBuffer,const ParticleStep&,const Buffer& ordered,const Buffer& fluid);
    void publish(VkCommandBuffer,const Buffer& status);
    PxU32 count(PxU32 index) const { return static_cast<const PxU32*>(counts.mapped)[index]; }
};
} }
