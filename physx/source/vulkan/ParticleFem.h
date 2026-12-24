// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleSimulation.h"

namespace physx {
class NpPBDParticleSystem;
namespace vk {
// Borrowed from a prepared system until the shared frame fence. State bank
// three holds sorted Jacobi deltas until the particle update after both FEM
// passes. Errors must also reach the FEM report before either publication.
struct ParticleFem
{
    NpPBDParticleSystem* actor;
    const ParticleStep* step;
    const Buffer *ordered,*state,*metadata,*fluid,*work;
    PxU32 active;
};
} }
