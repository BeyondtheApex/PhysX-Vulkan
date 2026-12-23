// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleActor.h"

namespace physx {
class NpScene;
class PxPBDParticleSystem;
namespace vk {
struct SceneParticles
{
    PxArray<ParticleActor*> systems;
    ParticleBatch batch;
    PxU32 positions=0,velocities=0;
    // Snapshot after syncMaterialEvents, before starting any worker tasks.
    bool capture(NpScene&,PxPBDParticleSystem* const*,PxU32,bool rigid);
    bool run(ComputePass&,const Buffer& leaves,const Buffer& status,const PxVec3& gravity,
             float dt,bool tgs,bool substeps,PxU32& error);
};
} }
