// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <PxPhysicsAPI.h>
#include <cstdio>

namespace sdkBroadPhase {
using namespace physx;
// Low bit selects PGS/TGS. The final pair keeps the native GPU control.
inline PxBroadPhaseType::Enum type(PxU32 scenario)
{
    const PxBroadPhaseType::Enum choices[]={PxBroadPhaseType::eSAP,PxBroadPhaseType::eMBP,
        PxBroadPhaseType::eABP,PxBroadPhaseType::ePABP,PxBroadPhaseType::eGPU};
    return choices[scenario/2];
}
inline bool prepare(PxScene* scene,PxU32 scenario)
{
    if(!scene || scene->getBroadPhaseType()!=type(scenario) ||
       !(scene->getFlags()&PxSceneFlag::eENABLE_GPU_DYNAMICS) ||
       (scene->getFlags()&PxSceneFlag::eENABLE_DIRECT_GPU_API)) return false;
    const char* const names[]={"SAP","MBP","ABP","PABP","GPU"};
    std::printf("SDK broad phase %s %s\n",names[scenario/2],scenario&1?"TGS":"PGS");
    if(type(scenario)!=PxBroadPhaseType::eMBP) return true;
    const PxBroadPhaseRegion region={PxBounds3(PxVec3(-16.f),PxVec3(16.f)),nullptr};
    return scene->addBroadPhaseRegion(region)!=PX_MAX_U32 && scene->getNbBroadPhaseRegions()==1;
}
}
