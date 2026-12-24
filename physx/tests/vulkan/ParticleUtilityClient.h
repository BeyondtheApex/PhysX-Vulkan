// SPDX-License-Identifier: Apache-2.0
#pragma once

constexpr PxU32 count=1024;
#include "InstalledClient/ParticleIO.h"

struct Trace
{
    const char* label;
    bool exactW;
    FILE* file;
    PxU32 samples=0,changed=0,bitChanges=0,errors=0;
    float peak=0;
    bool compare(const PxVec4* result,PxU32 n)
    {
        if(!result) return false;
        for(PxU32 i=0;i<n;++i) if(!result[i].isFinite()) return false;
#ifdef TEST_CUDA
        samples+=4*n;
        return std::fwrite(result,sizeof(PxVec4),n,file)==n;
#else
        PxVec4 expected[count];
        if(std::fread(expected,sizeof(PxVec4),n,file)!=n) return false;
        for(PxU32 i=0;i<n;++i)
        {
            if(!expected[i].isFinite()) return false;
            for(PxU32 k=0;k<4;++k)
            {
                const float d=std::abs(expected[i][k]-result[i][k]);
                if(d>peak) peak=d;
                const bool different=std::memcmp(&expected[i][k],&result[i][k],sizeof(float))!=0;
                if(different) ++bitChanges;
                if(d!=0.f) ++changed;
                if(d>1e-6f || (exactW && k==3 && different))
                {
                    if(!errors) std::printf("%s first difference %u CUDA %.9g Vulkan %.9g\n",
                                           label,samples,expected[i][k],result[i][k]);
                    ++errors;
                }
                ++samples;
            }
        }
        return true;
#endif
    }
};

#ifndef TEST_CUDA
#include "ParticleUtilityCommands.h"
#endif

template<class Cloud,class Scene>
int utilityMain(int argc,char** argv,const char* label,bool exactW,Cloud cloud,Scene sceneTest)
{
#ifdef TEST_CUDA
    if(argc!=2) return 1;
    constexpr auto mode="wb";
#else
    if(!regressionDevice::parse(argc,argv,2)) return 1;
    constexpr auto mode="rb";
#endif
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    struct Hook final : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
#ifdef TEST_CUDA
    auto* ctx=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=ctx && ctx->contextIsValid() && PxGetPhysicsGpu();
#else
    regressionDevice::config.enableValidation=true;
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    bool ok=ctx!=nullptr;
#endif
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    Trace trace={label,exactW,nullptr};
    ok=ok && cpu && physics && !fopen_s(&trace.file,argv[1],mode) && cloud(*physics,*ctx,trace);
    if(ok) std::printf("%s cloud: %u components\n",label,trace.samples);
    for(PxU32 i=0;i<2 && ok;++i) ok=sceneTest(*physics,*ctx,*cpu,trace,i!=0);
#ifndef TEST_CUDA
    if(ok && (std::fgetc(trace.file)!=EOF || std::ferror(trace.file))) ok=false;
#endif
    if(trace.file && std::fclose(trace.file)) ok=false;
    std::printf("%s full: %u components, %u changed, %u outliers, peak %.9g, %u bit differences\n",
                label,trace.samples,trace.changed,trace.errors,trace.peak,trace.bitChanges);
    if(cpu) cpu->release();
    if(ctx) ctx->release();
    if(physics) physics->release();
    foundation->release();
    if(!ok) return 1;
    return trace.errors?2:0;
}
