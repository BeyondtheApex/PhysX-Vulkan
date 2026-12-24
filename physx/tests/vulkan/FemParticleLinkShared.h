// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "FemLinkShared.h"

#ifndef TEST_CUDA
#include <PxVulkanParticleBuffer.h>
#endif

namespace {
constexpr PxU32 count=2;
#include "InstalledClient/ParticleIO.h"

// Two independent systems can hit the same articulation link and the
// same deformable. Each has a separate phase table, buffer and output.
struct Cloud
{
    PxPBDParticleSystem* system=nullptr;
    PxPBDMaterial* material=nullptr;
#ifdef TEST_CUDA
    PxParticleBuffer* buffer=nullptr;
#else
    PxVulkanParticleBuffer* buffer=nullptr;
#endif
    Particles data;
    ~Cloud()
    {
        PX_RELEASE(system);
        PX_RELEASE(buffer);
        PX_RELEASE(material);
    }
    bool init(PxPhysics& sdk,PxScene& scene,Context& ctx,PxU32 mode,PxU32 id,bool surface=false)
    {
#ifdef TEST_CUDA
        system=sdk.createPBDParticleSystem(ctx);
        buffer=sdk.createParticleBuffer(count+1,&ctx);
#else
        system=PxCreateVulkanPBDParticleSystem(sdk,ctx);
        buffer=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
#endif
        material=sdk.createPBDMaterial(0,0,0,0,0,0,0,0,0);
        if(!system || !buffer || !material) return false;
#ifdef TEST_PARTICLE_GRID
        system->setGridSizeX(id?40:24);
        system->setGridSizeY(id?56:40);
        system->setGridSizeZ(id?24:56);
#endif
        if(!scene.addActor(*system)) return false;
        system->setSolverIterationCounts(4,1);
        system->setRestOffset(.03125f);
        system->setContactOffset(.0625f);
        if(!(mode&2)) system->setSimulationFilterData(PxFilterData(1,0,0,0));
        data.phase[0]=data.phase[1]=system->createPhase(material,PxParticlePhaseFlags());
        if(surface)
        {
            data.position[0]=PxVec4(id?.28125f:.25f,.25f,-.29296875f,1);
            data.velocity[0]=PxVec4(0,0,.5f,0);
            data.position[1]=PxVec4(id?.125f:.375f,.25f,.046875f,1);
            data.velocity[1]=PxVec4(0,0,-.25f,0);
        }
        else
        {
            data.position[0]=PxVec4(id?.28125f:.25f,-.2578125f,.25f,1);
            data.velocity[0]=PxVec4(0,.5f,0,0);
            data.position[1]=PxVec4(id?.125f:.375f,.25f,-.015625f,1);
            data.velocity[1]=PxVec4(0,0,.25f,0);
        }
        if(!transfer(ctx,*buffer,data,true)) return false;
        buffer->setNbActiveParticles(count);
        buffer->raiseFlags(PxParticleBufferFlag::eALL);
        system->addParticleBuffer(buffer);
        return true;
    }
};
}
