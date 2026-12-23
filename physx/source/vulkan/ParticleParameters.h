// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleSimulation.h"

namespace physx { namespace vk {

// Defaults follow Sc::ParticleSystemShapeCore. The scene supplies the
// effective solver counts after combining all participating systems.
struct ParticleParameters
{
    float contact=.1f+.001f,solid=.1f,rest=.1f*.6f,boundaryScale=0.f;
    float neighborhoodScale=1.01f,maxVelocity=1.e6f;
    PxU32 maxNeighbors=96,x=128,y=128,z=128;
    PxU32 locks=0;
    bool potentials=false,disableSelfCollision=false,speculative=false;
    float shapeContactDistance=.1f+.001f;
};

class ParticleCalibration
{
    ParticleFluid cached={};
    bool calibrate(float radius,float rest);
public:
    // Fill physical constants without changing buffer capacities, phase
    // maps, material pointers, scene gravity or the optional boundary input.
    bool configure(ParticleStep&,const ParticleParameters&,float dt,PxU32 positions,
                   PxU32 velocities,bool tgs,bool forcesEachIteration);
};
} }
