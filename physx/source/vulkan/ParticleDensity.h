// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticlePredict.h"

namespace physx { namespace vk {

struct ParticleFluid
{
    float radius,restOffset,restDensity,surfaceScale,spiky1,spiky2,lambdaScale,boundary;
    bool potentials,disabled;
};

// Use a separate descriptor set per concurrently recorded particle system.
// Output layout in words: sticky status (caller clears), imported upstream
// status, evaluation status, reserved, 4*groups material derivatives,
// 4*n normals, 2*n potentials, n constraints, n boundary densities (input).
// Temporary derived values and particle results follow the published region.
class ParticleDensity : public ComputePass
{
public:
    explicit ParticleDensity(Context& ctx_) : ComputePass(ctx_) {}
    bool init();
    bool record(VkCommandBuffer target,const ParticleGrid&,const ParticleFluid&,
                const Buffer& ordered,const Buffer& metadata,const Buffer& upstream,
                const ParticlePredict::Neighborhood&,const Buffer& result);
};
} }
