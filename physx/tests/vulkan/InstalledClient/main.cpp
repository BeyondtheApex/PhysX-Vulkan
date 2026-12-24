// SPDX-License-Identifier: Apache-2.0
// Build the same scene against the original SDK with TEST_CUDA for comparison.
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#else
#ifdef PX_TEST_PARTICLE_CLIENT
#include "RegressionDevice.h"
#endif
#include <PxVulkanParticleBuffer.h>
#include <PxVulkanDirectGPUAPI.h>
#include "RendererDevice.h"
#if !defined(PX_SUPPORT_VULKAN_PHYSX) || !defined(DISABLE_CUDA_PHYSX)
#error The Vulkan client requires the Vulkan SDK build without CUDA.
#endif
#endif
#include <PxPhysicsAPI.h>
#include <cstdio>
#include <chrono>
#include <algorithm>
#include <cstring>

using namespace physx;
constexpr PxU32 count=1024;
#include "ParticleIO.h"
#include "ParticleCallbacks.h"
#include "ParticleDiffuse.h"

static bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,bool tgs,bool pairs,bool fluid,FILE* trace,const char* benchmarkLabel=nullptr)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.gravity=PxVec3(0,-8,0);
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
    auto* material=fluid?sdk.createPBDMaterial(.2f,.05f,0,.1f,.25f,.1f,.05f,0,0)
                        :sdk.createPBDMaterial(.2f,0,0,.1f,0,0,0,0,0);
    auto simulate=[&]() {
        if(!scene || !system || !user || !material || !scene->addActor(*system)) return false;
        system->setSolverIterationCounts(4,1);
        system->setContactOffset(.125f);
        PxParticlePhaseFlags flags=PxParticlePhaseFlag::eParticlePhaseSelfCollide;
        if(fluid) flags|=PxParticlePhaseFlag::eParticlePhaseFluid;
        const PxU32 phase=system->createPhase(material,flags);
        Particles data;
        for(PxU32 i=0;i<count;++i)
        {
            const float spacing=pairs?.1f:.5f;
            data.position[i]=fluid ? PxVec4(spacing*(i%32),.01f*(i%7),spacing*(i/32),1)
                                   : PxVec4(.5f*(i%32)-(pairs&&(i&1)?.375f:0.f),0,.5f*(i/32),1);
            data.velocity[i]=PxVec4(2,0,0,0);
            data.phase[i]=phase;
        }
        if(material->getFriction()!=.2f || sdk.getNbPBDMaterials()!=1 || !transfer(ctx,*user,data,true)) return false;
        user->setNbActiveParticles(count);
        user->raiseFlags(PxParticleBufferFlag::eALL);
        system->addParticleBuffer(user);
        const bool benchmark=benchmarkLabel!=nullptr;
        constexpr PxU32 warmup=32, samples=128;
        double times[samples]={};
        const PxU32 frames=benchmark?warmup+samples:(fluid?32u:8u);
        for(PxU32 frame=1;frame<=frames;++frame)
        {
            PxU32 error=0;
            using Clock=std::chrono::steady_clock;
            const auto start=benchmark?Clock::now():Clock::time_point{};
            if(!scene->simulate(fluid?1.f/60.f:.125f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
            if(benchmark)
            {
                if(frame>warmup) times[frame-warmup-1]=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
                if(frame<frames) continue;
            }
            if(!transfer(ctx,*user,data,false)) return false;
            if(trace && std::fwrite(&data,sizeof(data),1,trace)!=1) return false;
            const float f=float(frame);
            const float y=-f*(f+(tgs?.25f:1.f))/16.f;
            for(PxU32 i=0;i<count;++i)
            {
                const auto& p=data.position[i];
                const auto& v=data.velocity[i];
                if(fluid)
                {
                    if(!p.isFinite() || !v.isFinite() || p.w!=1 || data.phase[i]!=phase) return false;
                    if(i==0 && (p.y>=0 || v.y>=0)) return false;
                    continue;
                }
                const float freeX=.5f*(i%32)+f*.25f;
                const bool horizontal=pairs ? ((i&1)?(p.x>freeX-.375f && v.x>2):(p.x<freeX && v.x<2))
                                             :(p.x==freeX && v.x==2);
                if(!horizontal || !p.isFinite() || !v.isFinite() || p.y!=y || p.z!=.5f*(i/32) || p.w!=1 ||
                   v.y!=-f || v.z!=0 || data.phase[i]!=phase)
                {
                    std::printf("TGS=%d frame %u particle %u got p=(%g,%g,%g,%g) v=(%g,%g,%g) phase=%u expected y=%g\n",
                        int(tgs),frame,i,p.x,p.y,p.z,p.w,v.x,v.y,v.z,data.phase[i],y);
                    return false;
                }
            }
        }
        if(benchmark)
        {
            std::sort(times,times+samples);
            std::printf("Particle frame %s TGS dense fluid: %u warmup, %u frames, p50 %.3f us p95 %.3f us max %.3f us\n",
                        benchmarkLabel,warmup,samples,times[(samples+1)/2-1],times[(samples*95+99)/100-1],times[samples-1]);
            return true;
        }
        const char* name=fluid?(pairs?"dense fluid":"sparse fluid"):(pairs?"pairs":"free");
        std::printf("Particle client %s %s: 1024 particles x %u frames passed\n",tgs?"TGS":"PGS",name,frames);
        return true;
    };
    const bool ok=simulate();
    if(system) system->release();
    if(user) user->release();
    if(material) material->release();
    if(scene) scene->release();
    return ok;
}

int main(int argc,char** argv)
{
#ifdef PX_TEST_PARTICLE_CLIENT
    if(!regressionDevice::parse(argc,argv,2)) return 3;
    regressionDevice::config.enableValidation=true;
#endif
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
#ifdef TEST_CUDA
    struct LocalGpuModule : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } module;
    PxSetPhysXGpuLoadHook(&module);
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
#elif defined(PX_TEST_PARTICLE_CLIENT)
    auto* context=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(context) regressionDevice::report(*context);
#else
    auto* context=PxCreateVulkanContext(*foundation);
#endif
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    bool ok=physics && context && cpu;
    FILE* trace=nullptr;
    const bool benchmark=argc>1 && !std::strcmp(argv[1],"--benchmark");
    if(argc>1 && !benchmark)
    {
#ifdef _MSC_VER
        if(fopen_s(&trace,argv[1],"wb")!=0) ok=false;
#else
        if(!(trace=std::fopen(argv[1],"wb"))) ok=false;
#endif
    }
    if(ok && benchmark)
    {
#ifdef TEST_CUDA
        ok=run(*physics,*context,*cpu,true,true,true,nullptr,"CUDA");
#else
        RendererDevice renderer;
        auto* shared=renderer.create(*foundation,*context);
        ok=shared && run(*physics,*context,*cpu,true,true,true,nullptr,"owned") &&
            run(*physics,*shared,*cpu,true,true,true,nullptr,"borrowed");
        if(shared) shared->release();
        ok=ok && renderer.verifyAfterRelease();
#endif
    }
    else if(ok)
    {
        ok=indexTest(*physics,*context,*cpu);
#ifndef TEST_CUDA
        {
            RendererDevice renderer;
            auto* shared=renderer.create(*foundation,*context);
            if(!shared) ok=false;
            else
            {
                ok&=PxGetVulkanDeviceCapabilities(*shared).enabledFeatures==0;
                ok&=run(*physics,*shared,*cpu,true,true,true,nullptr);
                shared->release();
                ok&=renderer.verifyAfterRelease();
                if(ok) std::puts("Renderer device: shared particle buffers and queue lifetime passed");
            }
        }
#endif
        for(int i=0;i<8;++i)
            ok&=run(*physics,*context,*cpu,(i&1)!=0,(i&2)!=0,i>=4,trace);
        for(int i=0;i<2;++i)
            ok&=runCallbacks(*physics,*context,*cpu,i!=0,true,trace);
        for(int i=0;i<6;++i)
            ok&=runDiffuse(*physics,*context,*cpu,(i&1)!=0,trace,i/2);
    }
    if(trace && std::fclose(trace)!=0) ok=false;
#ifndef TEST_CUDA
    if(ok) std::printf("Installed PhysX Vulkan particle client passed on %s\n",context->getDeviceName());
#endif
    if(cpu) cpu->release();
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}
