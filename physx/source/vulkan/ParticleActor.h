// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleBindings.h"
#include "ParticleParameters.h"
#include "ParticleMaterials.h"
#include "foundation/PxBounds3.h"

namespace physx { namespace vk {
class ParticleVolume;
struct ParticleActor
{
    ParticleVolume* volume=nullptr;
    ParticleBindings bindings;
    ParticleCalibration calibration;
    ParticleParameters params;
    ParticleMaterials materials;
    ParticleStep step={};
    PxU32 gpuIndex=PX_MAX_U32;
    PxVulkanParticleSystemCallback* callback=nullptr;
    PxVulkanParticleSystemViews previous={},current={};
    PxBounds3 bounds=PxBounds3::empty();
    explicit ParticleActor(Context& ctx):bindings(ctx) {}
};
} }
