// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#else
#include "RegressionDevice.h"
#endif
#include "Bench.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace physx;
#include "Signature.h"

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

struct Errors final : PxDefaultErrorCallback
{
    std::atomic<bool> failed{false};
    void reportError(PxErrorCode::Enum code,const char* message,const char* path,int line) override
    {
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        PxDefaultErrorCallback::reportError(code,message,path,line);
    }
};

#include "Flight.h"
}

int main(int argc,char** argv)
{
    bench::Options o;
    if(!o.parse(argc,argv) || std::strcmp(o.scene,"broad") || o.count<192 ||
       o.count>50000 || (o.count&1) || o.frames+o.warmup<17) return 2;
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=context && context->contextIsValid() && PxGetPhysicsGpu();
#else
    auto* context=PxCreateVulkanContext(*foundation,regressionDevice::config);
    bool ok=context!=nullptr;
    if(ok)
    {
        regressionDevice::report(*context);
        if(o.diag || o.check) PxSetVulkanComputeStatisticsEnabled(*context,true);
    }
#endif
    ok=ok && sdk && cpu && run(*sdk,*context,*cpu,o,errors);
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
