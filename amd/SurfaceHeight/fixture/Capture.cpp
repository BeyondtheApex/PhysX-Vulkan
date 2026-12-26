// SPDX-License-Identifier: Apache-2.0
#include "PxPhysicsAPI.h"
#include "PxVulkanDeformableSurface.h"
#include "PxDeformableAttachment.h"
#include "PxDeformableElementFilter.h"
#include "extensions/PxDefaultAllocator.h"
#include "extensions/PxDefaultSimulationFilterShader.h"
#include "extensions/PxRigidActorExt.h"
#include "task/PxCpuDispatcher.h"
#include "task/PxTask.h"
#include "RegressionDevice.h"
#include <atomic>
#include <string>
#include <fstream>
#include <cmath>
#include <cstring>
#include <cstdio>

using namespace physx;
#include "SurfaceHeight.h"

struct Errors : PxErrorCallback
{
    std::atomic<bool> failed{false};
    void reportError(PxErrorCode::Enum code,const char* msg,const char*,int) override
    {
        failed.store(true);
        std::fprintf(stderr,"PhysX [%d] %s\n",int(code),msg);
    }
};

int main(int argc,char** argv)
{
    if(!regressionDevice::parse(argc,argv,1)) return 2;
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 4;
    auto& config=regressionDevice::config;
    config.enableValidation=true;
    auto* ctx=PxCreateVulkanContext(*foundation,config);
    if(!ctx) { foundation->release(); return 5; }
    regressionDevice::report(*ctx);
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    std::ofstream trace("actual.fp32",std::ios::binary);
    PxU32 differences=0;
    const bool ok=physics && trace && surfacePinScenes(trace,*physics,*ctx,"./surface-height-v1.ref",34,differences);
    trace.close();
    if(physics) physics->release();
    ctx->release();
    foundation->release();
    if(!ok || !trace || errors.failed.load()) return 6;
    return differences ? 7 : 0;
}
