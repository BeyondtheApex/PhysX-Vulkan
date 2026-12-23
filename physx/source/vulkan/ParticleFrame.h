// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticlePredict.h"

namespace physx { namespace vk {

struct ParticleMotion
{
    float dt,maxVelocity,velocityScale,epsilon;
    PxU32 locks; // PxParticleLockFlag bits
    PxU32 positionIterations=0; // optional automatic TGS stepping
};

// Prepare descriptors just once for a command buffer. Call step before
// position iterations and finish after all velocity constraints. The work
// bank contains two sticky status words (caller clears), two reserved words
// and capacity float4 velocity corrections in sorted order.
class ParticleFrame : public ComputePass
{
    struct Push
    {
        PxU32 capacity,groups,materials,stride,flags,row,stage,locks;
        float dt,invTotalDt,velocityScale,maxVelocity,gx,gy,gz,epsilon;
        PxU32 corrections;
    } params={};
    static_assert(sizeof(Push)==68,"Particle frame push layout");
    VkCommandBuffer target=VK_NULL_HANDLE;
    void pair(PxU32);
public:
    explicit ParticleFrame(Context& ctx_) : ComputePass(ctx_) {}
    bool init();
    bool prepare(VkCommandBuffer,const ParticleGrid&,const ParticleMotion&,const Buffer& ordered,
                 const Buffer& metadata,const Buffer& state,const Buffer& work,PxU32 corrections=4);
    bool step(bool first);
    bool finalizeVelocity();
    bool integrate();
};
} }
