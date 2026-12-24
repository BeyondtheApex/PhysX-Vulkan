// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include <PxVulkanParticleBuffer.h>
#include "RegressionDevice.h"
#include <atomic>
#include <cstring>
using namespace physx;

namespace {
constexpr PxU32 count=1;
#include "InstalledClient/ParticleIO.h"

struct Errors final : PxDefaultErrorCallback
{
    std::atomic<PxU32> running{0},unsupported{0},buffers{0},other{0};
    void reportError(PxErrorCode::Enum code,const char* text,const char* file,int line) override
    {
        if(code==PxErrorCode::eINVALID_OPERATION)
        {
            if(std::strstr(text,"Cannot change a running Vulkan particle callback")) { ++running; return; }
            if(std::strstr(text,"Particle buffer belongs to a running scene") ||
               std::strstr(text,"Removal requires an idle particle system")) { ++buffers; return; }
            if(std::strstr(text,"PxSetVulkanParticleSystemCallback")) { ++unsupported; return; }
        }
        if(code!=PxErrorCode::eDEBUG_INFO) ++other;
        PxDefaultErrorCallback::reportError(code,text,file,line);
    }
};

struct Legacy final : PxParticleSystemCallback
{
    using View=PxGpuMirroredPointer<PxGpuParticleSystem>;
    bool invoked=false;
    void onBegin(const View&,CUstream) override { invoked=true; }
    void onAdvance(const View&,CUstream) override { invoked=true; }
    void onPostSolve(const View&,CUstream) override { invoked=true; }
};
struct Native final : PxVulkanParticleSystemCallback
{
    using View=PxVulkanParticleSystemViews;
    Legacy legacy;
    Native* replacement=nullptr;
    PxVulkanParticleBuffer* buffer=nullptr;
    PxU32 calls=0,accepted=0;
    bool attempt=true;
    bool check(const View& v,PxU32 stage)
    {
        if(!v.system || calls++%3!=stage) return false;
        if(attempt)
        {
            // Deliberately exercise forbidden registration during recording.
            // Do not submit commands or retain the borrowed view.
            auto& actor=*v.system;
            actor.setParticleSystemCallback(nullptr);
            actor.setParticleSystemCallback(&legacy);
            if(PxSetVulkanParticleSystemCallback(actor,nullptr)) ++accepted;
            if(PxSetVulkanParticleSystemCallback(actor,replacement)) ++accepted;
            if(!stage)
            {
                buffer->setNbActiveParticles(0);
                actor.removeParticleBuffer(buffer);
            }
        }
        return true;
    }
    bool onBegin(const View& v,VkCommandBuffer) override { return check(v,0); }
    bool onAdvance(const View& v,VkCommandBuffer) override { return check(v,1); }
    bool onPostSolve(const View& v,VkCommandBuffer) override { return check(v,2); }
};

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,bool split)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    if(split) desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API|PxSceneFlag::eDISABLE_SLEEPING;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
    auto* actor=PxCreateVulkanPBDParticleSystem(sdk,ctx);
    auto* user=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
    auto* material=sdk.createPBDMaterial(0,0,0,0,0,0,0,0,0);
    auto* wall=split?sdk.createRigidStatic(PxTransform(PxVec3(0,-8,0))):nullptr;
    auto* solid=split?sdk.createMaterial(.5f,.25f,0):nullptr;
    Native probe,alternate;
    alternate.attempt=false;
    probe.replacement=&alternate;
    probe.buffer=user;
    auto simulate=[&]() {
        if(!scene || !actor || !user || !material || !PxSetVulkanParticleSystemCallback(*actor,&probe) ||
           !scene->addActor(*actor)) return false;
        if(split && (!wall || !solid || !PxRigidActorExt::createExclusiveShape(*wall,PxBoxGeometry(1,1,1),*solid) ||
                     !scene->addActor(*wall))) return false;
        actor->setGridSizeX(16);
        actor->setGridSizeY(16);
        actor->setGridSizeZ(16);
        Particles data;
        data.position[0]=PxVec4(0,0,0,1);
        data.velocity[0]=PxVec4(.5f,0,0,0);
        data.phase[0]=actor->createPhase(material,PxParticlePhaseFlags());
        if(!transfer(ctx,*user,data,true)) return false;
        user->setNbActiveParticles(count);
        user->raiseFlags(PxParticleBufferFlag::eALL);
        actor->addParticleBuffer(user);
        auto tick=[&]() {
            PxU32 error=0;
            if(!scene->simulate(.03125f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
            return transfer(ctx,*user,data,false);
        };
        if(!tick() || user->getNbActiveParticles()!=count) return false;
        const bool retained=!actor->getParticleSystemCallback() && PxGetVulkanParticleSystemCallback(*actor)==&probe;
        actor->setParticleSystemCallback(&probe.legacy);
        const bool refused=actor->getParticleSystemCallback()==nullptr;
        actor->setParticleSystemCallback(nullptr);
        probe.attempt=false;
        if(!tick() || probe.calls!=6 || !PxSetVulkanParticleSystemCallback(*actor,nullptr) ||
           PxGetVulkanParticleSystemCallback(*actor) || !tick()) return false;
        std::printf("Split %u, retained %u, refused %u, accepted %u, calls %u, x %.9g\n",
                    unsigned(split),unsigned(retained),unsigned(refused),probe.accepted,probe.calls,data.position[0].x);
        return retained && refused && !probe.accepted && !probe.legacy.invoked && !alternate.calls &&
               probe.calls==6 && data.position[0].x==.046875f;
    };
    const bool ok=simulate();
    PX_RELEASE(actor);
    PX_RELEASE(user);
    PX_RELEASE(material);
    PX_RELEASE(wall);
    PX_RELEASE(solid);
    PX_RELEASE(scene);
    return ok;
}
}
int main(int argc,char** argv)
{
    const bool plain=argc>1 && !std::strcmp(argv[1],"--default");
    if(!regressionDevice::parse(argc,argv,plain?2:1)) return 1;
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback fallback;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,plain?fallback:errors);
    if(!foundation) return 1;
    regressionDevice::config.enableValidation=true;
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    bool ok=sdk && ctx && cpu;
    if(ok)
    {
        regressionDevice::report(*ctx);
        ok=run(*sdk,*ctx,*cpu,false);
        ok=run(*sdk,*ctx,*cpu,true) && ok;
    }
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    foundation->release();
    if(!plain)
    {
        std::printf("Callback errors running %u, unsupported %u, buffers %u, other %u\n",errors.running.load(),
                    errors.unsupported.load(),errors.buffers.load(),errors.other.load());
        ok=ok && errors.running==24 && errors.unsupported==2 && errors.buffers==4 && !errors.other;
    }
    if(ok) std::puts("Particle callback registration passed");
    return ok?0:1;
}
