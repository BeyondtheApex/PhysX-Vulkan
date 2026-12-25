// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanContext.h"

namespace physx {
namespace Bp { class BroadPhase; }
namespace vk {
    class Context;
    struct SceneShapeCache;
    SceneShapeCache& shapeCache(Bp::BroadPhase&);
    Context& sceneDevice(Bp::BroadPhase&);
    void failScene(Bp::BroadPhase&);
    Bp::BroadPhase* createBroadPhase(const PxBroadPhaseDesc&, PxVulkanContext&);
    Bp::BroadPhase* createSceneBroadPhase(const PxSceneDesc&, PxVulkanContext&);
    PxU32 broadPhasePairDemand(const Bp::BroadPhase&);
    bool hasBroadPhaseError(const Bp::BroadPhase&);
}
}
