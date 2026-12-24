// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <PxPhysicsAPI.h>
#include <initializer_list>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include "RegressionDevice.h"
#endif
#include <cstdio>
#include <cmath>
#include <cstring>
using namespace physx;

namespace {
#ifdef TEST_CUDA
using Context=PxCudaContextManager;
struct Hook final : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
#else
using Context=PxVulkanContext;
#endif
struct Trace
{
    FILE* file=nullptr;
    PxU32 samples=0,errors=0,different=0;
    float peak=0;
    bool compare(const PxVec4* values,PxU32 n,PxU32 frame,const char* label)
    {
        for(PxU32 i=0;i<n;++i) if(!values[i].isFinite()) return false;
        samples+=4*n;
#ifdef TEST_CUDA
        PX_UNUSED(frame); PX_UNUSED(label);
        return std::fwrite(values,16,n,file)==n;
#else
        if(n>16) return false;
        PxVec4 reference[16];
        if(std::fread(reference,16,n,file)!=n) return false;
        for(PxU32 i=0;i<n;++i)
        {
            if(!reference[i].isFinite()) return false;
            for(PxU32 j=0;j<4;++j)
            {
                const float a=reference[i][j],b=values[i][j],diff=std::abs(a-b);
                peak=PxMax(peak,diff);
                if(std::memcmp(&a,&b,4)) ++different;
                if(diff>1e-6f)
                {
                    if(!errors) std::printf("First difference frame=%u %s[%u][%u] CUDA %.9g Vulkan %.9g\n",frame,label,i,j,a,b);
                    ++errors;
                }
            }
        }
        return true;
#endif
    }
};

template<size_t Count,class Run>
int sceneTraceMain(int argc,char** argv,const char* label,const PxU32 (&modes)[Count],Run run)
{
#ifdef TEST_CUDA
    if(argc!=2) return 1;
    const char* openMode="wb";
#else
    if(!regressionDevice::parse(argc,argv,2)) return 1;
    const char* openMode="rb";
#endif
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* ctx=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=ctx && ctx->contextIsValid() && PxGetPhysicsGpu();
#else
    regressionDevice::config.enableValidation=true;
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    bool ok=ctx!=nullptr;
#endif
    Trace total;
    ok=ok && cpu && sdk && !fopen_s(&total.file,argv[1],openMode);
    for(PxU32 mode:modes)
    {
        if(!ok) break;
        Trace trace{total.file};
        ok=run(*sdk,*ctx,*cpu,mode,trace);
        std::printf("Mode %u %s %u components, %u outliers, peak %.9g, %u bit differences\n",mode,ok?"complete":"failed",
                    trace.samples,trace.errors,trace.peak,trace.different);
        total.samples+=trace.samples;
        total.errors+=trace.errors;
        total.peak=PxMax(total.peak,trace.peak);
        total.different+=trace.different;
    }
#ifndef TEST_CUDA
    if(ok && (std::fgetc(total.file)!=EOF || std::ferror(total.file))) ok=false;
#endif
    if(total.file && std::fclose(total.file)) ok=false;
    std::printf("%s full: %u components, %u outliers, peak %.9g, %u bit differences\n",
                label,total.samples,total.errors,total.peak,total.different);
    if(cpu) cpu->release();
    if(ctx) ctx->release();
    if(sdk) sdk->release();
    foundation->release();
    return !ok?1:total.errors?2:0;
}
}
