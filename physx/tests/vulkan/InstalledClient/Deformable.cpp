// SPDX-License-Identifier: Apache-2.0
#include "PxPhysicsAPI.h"
#include "PxVulkanContext.h"
#include "PxVulkanDeformableVolume.h"
#include "PxVulkanDeformableSurface.h"
#include <cstring>
#include <vector>
#include "extensions/PxDefaultAllocator.h"
#include "extensions/PxDeformableVolumeExt.h"
#include "task/PxCpuDispatcher.h"
#include "task/PxTask.h"
#include <cstdio>
#include <initializer_list>

using namespace physx;
namespace {
using DeviceContext=PxVulkanContext;
struct Dispatcher : PxCpuDispatcher
{
    void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
    PxU32 getWorkerCount() const override { return 0; }
};
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return PxFilterFlag::eDEFAULT;
}
#include "DeformableMaterialRegression.h"
#include "DeformableShapeRegression.h"
#include "VolumeActorRegression.h"
#include "SurfaceActorRegression.h"
}

int main()
{
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    PxVulkanContextDesc desc;
    auto* context=PxCreateVulkanContext(*foundation,desc);
    bool ok=context && physics && testDeformableShapes(*physics) && testSurfaceActor(*physics,*context) && testVolumeActor(*physics,*context) && testDeformableMaterials(*physics,*context);
    if(physics) physics->release();
    if(context) context->release();
    foundation->release();
    return ok?0:1;
}
