// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleSimulation.h"
#include "PxParticleSystemFlag.h"

namespace physx {
class PxScene;
class PxPBDMaterial;
namespace vk {

// A phase group keeps the SDK's material handle, not a pointer to mutable
// application state. Snapshot only after the scene has synced its events.
class ParticleMaterials
{
    PxArray<PxU32> handles;
    PxArray<PxU32> records;
    PxU32 high=0;
public:
    bool createPhase(PxPBDMaterial&,PxParticlePhaseFlags,PxU32& phase);
    // The step borrows the tables until the next edit or snapshot.
    bool snapshot(PxScene&,Context&,ParticleStep&);
};
} }
