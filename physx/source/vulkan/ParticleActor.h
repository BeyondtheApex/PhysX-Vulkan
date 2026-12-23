// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleBindings.h"
#include "ParticleParameters.h"
#include "ParticleMaterials.h"
#include "foundation/PxBounds3.h"

namespace physx { namespace vk {
struct ParticleActor
{
    ParticleBindings bindings;
    ParticleCalibration calibration;
    ParticleParameters params;
    ParticleMaterials materials;
    ParticleStep step={};
    PxVulkanParticleSystemCallback* callback=nullptr;
    PxVulkanParticleSystemViews previous={},current={};
    PxBounds3 bounds=PxBounds3::empty();
    explicit ParticleActor(Context& ctx):bindings(ctx) {}
};
} }
