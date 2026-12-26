// SPDX-License-Identifier: Apache-2.0
// Dense, self-colliding dam break and granular slide in the same open tank.
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#else
#include <PxVulkanParticleBuffer.h>
#include "RegressionDevice.h"
#include "PxVulkanDevice.h"
#endif
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include "Bench.h"

using namespace physx;

namespace {
// Reuse exactly the installed client buffer upload and download, with
// compile-time sized arrays on the heap. Capacity = count + 1 in both SDKs.
template<PxU32 count>
struct IO
{
#include "InstalledClient/ParticleIO.h"
};

struct Errors final : PxDefaultErrorCallback
{
    std::atomic<bool> failed{false};
    void reportError(PxErrorCode::Enum code,const char* message,const char* path,int line) override
    {
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        PxDefaultErrorCallback::reportError(code,message,path,line);
    }
};

using Context=IO<1024>::Context;

template<PxU32 count>
bool run(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,const bench::Options& o)
{
    const bool fluid=!std::strcmp(o.scene,"fluid");
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=o.tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.gravity=PxVec3(0,-9.81f,0);
    if(o.tgs) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    auto* scene=sdk.createScene(desc);
    auto* system=sdk.createPBDParticleSystem(context,96);
    auto* user=sdk.createParticleBuffer(count+1,&context);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,context);
    auto* system=PxCreateVulkanPBDParticleSystem(sdk,context,96);
    auto* user=PxCreateVulkanParticleBuffer(sdk,count+1,context);
#endif
    auto* material=fluid?sdk.createPBDMaterial(.05f,.05f,0,.001f,10.f,.00704f,.0704f,0,0)
                        :sdk.createPBDMaterial(.35f,.05f,0,0,0,0,0,0,0);
    auto* solid=sdk.createMaterial(.3f,.3f,0);
    PxRigidStatic* tank[5]={};
    auto simulate=[&]() {
        if(!scene || !system || !user || !material || !solid) return false;
        constexpr float pitch=.1f;
        PxU32 width=1;
        while(width*width*width<count) ++width;
        const float size=width*pitch;
        // More run-out room in +X, retaining dense contacts along the bottom.
        const float x=size*.9f,z=size*.6f,h=size,t=.25f;
        auto box=[&](PxU32 index,PxVec3 center,PxVec3 half) {
            auto* body=tank[index]=sdk.createRigidStatic(PxTransform(center));
            return body && PxRigidActorExt::createExclusiveShape(*body,PxBoxGeometry(half),*solid)
                        && scene->addActor(*body);
        };
        if(!box(0,PxVec3(0,-t,0),PxVec3(x+2*t,t,z+2*t)) ||
           !box(1,PxVec3(-x-t,h,0),PxVec3(t,h,z)) ||
           !box(2,PxVec3( x+t,h,0),PxVec3(t,h,z)) ||
           !box(3,PxVec3(0,h,-z-t),PxVec3(x,h,t)) ||
           !box(4,PxVec3(0,h, z+t),PxVec3(x,h,t))) return false;
        system->setContactOffset(.075f);
        system->setRestOffset(.05f);
        system->setParticleContactOffset(.09f);
        system->setSolidRestOffset(.05f);
        system->setFluidRestOffset(.05f);
        system->setSolverIterationCounts(4,1);
        if(!scene->addActor(*system)) return false;
        PxParticlePhaseFlags flags=PxParticlePhaseFlag::eParticlePhaseSelfCollide;
        if(fluid) flags|=PxParticlePhaseFlag::eParticlePhaseFluid;
        const PxU32 phase=system->createPhase(material,flags);
        using Particles=typename IO<count>::Particles;
        std::unique_ptr<Particles> data(new(std::nothrow) Particles);
        if(!data) return false;
        for(PxU32 i=0;i<count;++i)
        {
            const float px=(float(i%width)+.5f)*pitch-x+.025f;
            const float py=(float(i/(width*width))+.5f)*pitch;
            const float pz=(float((i/width)%width)+.5f)*pitch-.5f*size;
            data->position[i]=PxVec4(px,py,pz,1);
            data->velocity[i]=PxVec4(.5f,0,0,0);
            data->phase[i]=phase;
        }
        if(!IO<count>::transfer(context,*user,*data,true)) return false;
        user->setNbActiveParticles(count);
        user->raiseFlags(PxParticleBufferFlag::eALL);
        system->addParticleBuffer(user);
        bench::Timer timer(o);
        for(PxU32 frame=0;frame<o.warmup+o.frames;++frame)
        {
            PxU32 error=0;
            timer.begin(context);
            if(!scene->simulate(1.f/120.f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
            timer.end();
        }
        timer.report(context,o);
        PxSimulationStatistics stats;
        scene->getSimulationStatistics(stats);
        if(user->getNbActiveParticles()!=count || !IO<count>::transfer(context,*user,*data,false)) return false;
        double sx=0,sy=0,sz=0,speed2=0;
        float peak2=0,ymin=PX_MAX_F32,ymax=-PX_MAX_F32;
        PxU32 outside=0;
        for(PxU32 i=0;i<count;++i)
        {
            const PxVec4 p=data->position[i],v=data->velocity[i];
            const float s=v.getXYZ().magnitudeSquared();
            if(!p.isFinite() || !v.isFinite() || !PxIsFinite(s) || p.w!=1 || data->phase[i]!=phase) return false;
            sx+=p.x;
            sy+=p.y;
            sz+=p.z;
            speed2+=s;
            peak2=PxMax(peak2,s);
            ymin=PxMin(ymin,p.y);
            ymax=PxMax(ymax,p.y);
            if(p.y<0 || PxAbs(p.x)>x || PxAbs(p.z)>z) ++outside;
        }
        std::printf("STATE particles=%u width=%u particleContacts=%u cx=%.12g cy=%.12g cz=%.12g "
                    "minY=%.9g maxY=%.9g maxSpeed=%.9g kinetic=%.12g mechanical=%.12g outside=%u\n",
                    count,width,stats.gpuDynamicsMemoryConfigStatistics.particleContacts,
                    sx/count,sy/count,sz/count,ymin,ymax,PxSqrt(peak2),.5*speed2,.5*speed2+9.81*sy,outside);
        return !outside;
    };
    const bool ok=simulate();
    PX_RELEASE(system);
    PX_RELEASE(user);
    for(auto*& body:tank) PX_RELEASE(body);
    PX_RELEASE(material);
    PX_RELEASE(solid);
    PX_RELEASE(scene);
    return ok;
}
}

int main(int argc,char** argv)
{
    bench::Options o;
    if(!o.parse(argc,argv) || (std::strcmp(o.scene,"fluid") && std::strcmp(o.scene,"granular"))) return 2;
    using Trial=bool (*)(PxPhysics&,Context&,PxCpuDispatcher&,const bench::Options&);
    Trial trial=nullptr;
    switch(o.count)
    {
    case 1024: trial=run<1024>; break;
    case 10000: trial=run<10000>; break;
    case 100000: trial=run<100000>; break;
    case 500000: trial=run<500000>; break;
    default: return 2;
    }
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    struct Hook final : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=context && context->contextIsValid();
#else
    auto* context=PxCreateVulkanContext(*foundation,regressionDevice::config);
    bool ok=context!=nullptr;
    if(ok)
    {
        regressionDevice::report(*context);
        if(o.diag || o.check) PxSetVulkanComputeStatisticsEnabled(*context,true);
    }
#endif
    ok=ok && sdk && cpu && trial(*sdk,*context,*cpu,o);
#ifndef TEST_CUDA
    if(context && (o.diag || o.check))
    {
        const auto stats=PxGetVulkanComputeStatistics(*context);
        PxSetVulkanComputeStatisticsEnabled(*context,false);
        std::printf("Released device_B=%llu mapped_B=%llu\n",
                    (unsigned long long)stats.deviceBytes,(unsigned long long)stats.mappedBytes);
        if(stats.deviceBytes || stats.mappedBytes) ok=false;
    }
#endif
    PX_RELEASE(cpu);
    PX_RELEASE(context);
    PX_RELEASE(sdk);
    foundation->release();
    return ok && !errors.failed?0:1;
}
