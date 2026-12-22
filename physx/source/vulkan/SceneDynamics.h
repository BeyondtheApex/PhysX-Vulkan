// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "foundation/PxSimpleTypes.h"

namespace physx {
class PxSceneDesc;
class PxsContext;
class PxvNphaseImplementationFallback;
namespace Cm { class VirtualAllocatorCallback; }
namespace IG { class SimpleIslandManager; }
namespace Bp { class BroadPhase; }
namespace Dy { class Context; }
namespace vk {
Dy::Context* createSceneDynamics(PxsContext&,PxvNphaseImplementationFallback&,IG::SimpleIslandManager&,
                                 Cm::VirtualAllocatorCallback&,Bp::BroadPhase&,const PxSceneDesc&,PxU64);
}
}
