// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "foundation/PxSimpleTypes.h"
#include "foundation/PxVec3.h"

namespace physx {
class PxSceneDesc;
class PxsContext;
class PxvNphaseImplementationFallback;
namespace Cm { class VirtualAllocatorCallback; }
namespace IG { class SimpleIslandManager; }
namespace Bp { class BroadPhase; }
namespace Dy { class Context; }
namespace vk {
// Called before returning an island node to the allocation pool.
void retireBody(Dy::Context&,PxU32 node);
// Valid between the solver fence and the next simulation step.
void readBodyAcceleration(const Dy::Context&,PxU32 node,PxU32& lastNode,PxVec3& linear,PxVec3& angular);
Dy::Context* createSceneDynamics(PxsContext&,PxvNphaseImplementationFallback&,IG::SimpleIslandManager&,
                                 Cm::VirtualAllocatorCallback&,Bp::BroadPhase&,const PxSceneDesc&,PxU64);
}
}
