// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#ifndef TEST_CUDA
#include <PxVulkanParticleBuffer.h>
#endif

namespace {
constexpr PxU32 count=8;
#include "InstalledClient/ParticleIO.h"

#include "ParticleTerrainShapes.h"

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    const bool tgs=mode>=100;
    const PxU32 variant=mode%100;
    // The box always contributes an ordinary row. Vary insertion
    // order against one-way terrain and toggle both mid-simulation.
    const bool mesh=variant&1,second=variant&2,reverse=variant&4;
    const bool boundary=variant&8;
    const bool change=variant&16;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.gravity=PxVec3(0);
    if(tgs) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
    auto* system=sdk.createPBDParticleSystem(ctx);
    auto* user=sdk.createParticleBuffer(count+1,&ctx);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
    auto* system=PxCreateVulkanPBDParticleSystem(sdk,ctx);
    auto* user=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
#endif
    auto* fluid=sdk.createPBDMaterial(.2f,0,0,.1f,0,0,0,0,0);
    auto* solid=sdk.createMaterial(0,0,0);
    auto* floor=sdk.createRigidStatic(PxTransform(PxVec3(0,-.25f,0)));
    auto* extra=sdk.createRigidStatic(PxTransform(PxVec3(0,-.25f,0)));
    auto simulate=[&]() {
        if(!scene || !system || !user || !fluid || !solid || !floor || !extra || !scene->addActor(*system)) return false;
        system->setSolverIterationCounts(4,1);
        system->setContactOffset(.125f);
        system->setRestOffset(.0625f);
        system->setFluidBoundaryDensityScale(boundary?.375f:0.f);
        const PxU32 phase=system->createPhase(fluid,PxParticlePhaseFlags(PxParticlePhaseFlag::eParticlePhaseFluid)|PxParticlePhaseFlag::eParticlePhaseSelfCollide);
        Particles data;
        for(PxU32 i=0;i<count;++i)
        {
            data.position[i]=PxVec4(.125f+(i&1)*.078125f,.03125f+((i>>1)&1)*.0859375f,.09375f+(i>>2)*.078125f,1);
            data.velocity[i]=PxVec4(.125f,-.25f,.0625f,0);
            data.phase[i]=phase;
        }
        if(!transfer(ctx,*user,data,true)) return false;
        user->setNbActiveParticles(count);
        user->raiseFlags(PxParticleBufferFlag::eALL);
        system->addParticleBuffer(user);
        if(!PxRigidActorExt::createExclusiveShape(*floor,PxBoxGeometry(1,.25f,1),*solid)) return false;
        if(!(mesh?addMesh(sdk,*extra,*solid,true):addField(sdk,*extra,*solid))) return false;
        if(second && reverse && !scene->addActor(*extra)) return false;
        if(!scene->addActor(*floor)) return false;
        if(second && !reverse && !scene->addActor(*extra)) return false;
        for(PxU32 frame=0;frame<5;++frame)
        {
            if(change && frame==2)
            {
                system->setFluidBoundaryDensityScale(boundary?0.f:.375f);
                if(second) scene->removeActor(*extra);
                else if(!scene->addActor(*extra)) return false;
            }
            PxU32 error=0;
            if(!scene->simulate(.015625f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
            if(!transfer(ctx,*user,data,false)) return false;
            if(!trace.compare(data.position,count,frame,"position") || !trace.compare(data.velocity,count,frame,"velocity")) return false;
        }
        return true;
    };
    const bool ok=simulate();
    if(system) system->release();
    if(user) user->release();
    if(floor) floor->release();
    if(extra) extra->release();
    if(fluid) fluid->release();
    if(solid) solid->release();
    if(scene) scene->release();
    return ok;
}
}
int main(int argc,char** argv)
{
    const PxU32 modes[]={0,2,3,6,7,8,10,11,14,15,16,18,19,24,26,27,
                         100,102,103,106,107,108,110,111,114,115,116,118,119,124,126,127};
    return sceneTraceMain(argc,argv,"Particle boundary density",modes,run);
}
