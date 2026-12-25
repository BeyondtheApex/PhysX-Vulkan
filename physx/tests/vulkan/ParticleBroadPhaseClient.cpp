// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#include "SdkBroadPhaseCases.h"
#ifndef TEST_CUDA
#include <PxVulkanParticleBuffer.h>
#endif

namespace {
constexpr PxU32 count=1;
#include "InstalledClient/ParticleIO.h"

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 scenario,Trace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_PCM;
    if(scenario&1) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    desc.broadPhaseType=sdkBroadPhase::type(scenario);
    desc.solverType=scenario&1?PxSolverType::eTGS:PxSolverType::ePGS;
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
    auto* pm=sdk.createPBDMaterial(.2f,0,0,.1f,0,0,0,0,0);
    auto* rigid=sdk.createMaterial(.5f,.5f,0);
    auto* body=sdk.createRigidDynamic(PxTransform(PxIdentity));
    auto simulate=[&]() {
        if(!sdkBroadPhase::prepare(scene,scenario) || !system || !user || !pm || !rigid || !body ||
           !PxRigidActorExt::createExclusiveShape(*body,PxBoxGeometry(.5f,2,2),*rigid)) return false;
        body->setLinearDamping(0);
        body->setAngularDamping(0);
        if(!scene->addActor(*body)) return false;
        if(desc.broadPhaseType!=PxBroadPhaseType::eGPU)
        {
            // CUDA requires GPU dynamics AND a GPU broad phase for particles.
            // Reuse the rejected actor on a GPU scene to detect stale ownership.
            if(scene->addActor(*system) || system->getScene()) return false;
            PxU32 status=0;
            if(!scene->simulate(.0625f) || !scene->fetchResults(true,&status) || status) return false;
            scene->removeActor(*body);
            scene->release();
            desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
            scene=sdk.createScene(desc);
#else
            scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
            if(!scene || !scene->addActor(*body)) return false;
        }
        if(!scene->addActor(*system)) return false;
        system->setSolverIterationCounts(4,1);
        system->setContactOffset(.125f);
        system->setRestOffset(.0625f);
        system->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,true);
        Particles data={};
        data.phase[0]=system->createPhase(pm,{});
        for(PxU32 frame=0;frame<6;++frame)
        {
            if(frame==3)
            {
                scene->removeActor(*system);
                if(system->getScene() || !scene->addActor(*system) || system->getScene()!=scene) return false;
                body->setGlobalPose(PxTransform(PxIdentity));
                body->setLinearVelocity(PxVec3(0));
            }
            if(!(frame%3))
            {
                const float side=frame?-1.f:1.f;
                data.position[0]=PxVec4(side*.53125f,0,0,1);
                data.velocity[0]=PxVec4(-side*.25f,0,0,0);
                if(!transfer(ctx,*user,data,true)) return false;
                user->setNbActiveParticles(count);
                user->raiseFlags(PxParticleBufferFlag::eALL);
                if(!frame) system->addParticleBuffer(user);
            }
            PxU32 status=0;
            if(!scene->simulate(.0625f) || !scene->fetchResults(true,&status) || status) return false;
            scene->fetchResultsParticleSystem();
            if(!transfer(ctx,*user,data,false)) return false;
            const auto pose=body->getGlobalPose();
            const PxVec4 row[]={data.position[0],data.velocity[0],PxVec4(pose.p,0),
                PxVec4(pose.q.x,pose.q.y,pose.q.z,pose.q.w),
                PxVec4(body->getLinearVelocity(),0),PxVec4(body->getAngularVelocity(),0)};
            if(!trace.compare(row,6,frame,"particle and dynamic")) return false;
            // TGS applies the first impulse on the second step.
            if(frame%3==1)
            {
                std::printf("Impact %u particle %.9g body %.9g\n",frame,row[1].x,row[4].x);
                if((frame>3?-1.f:1.f)*row[4].x>=0) return false;
            }
        }
        return true;
    };
    const bool ok=simulate();
    PX_RELEASE(system);
    PX_RELEASE(user);
    PX_RELEASE(pm);
    PX_RELEASE(body);
    PX_RELEASE(rigid);
    PX_RELEASE(scene);
    return ok;
}
}
int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9};
    return sceneTraceMain(argc,argv,"Particle broad phase",modes,run);
}
