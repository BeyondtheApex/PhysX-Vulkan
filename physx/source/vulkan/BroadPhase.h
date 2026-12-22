// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanContext.h"

namespace physx {
namespace Bp { class BroadPhase; }
namespace vk {
    Bp::BroadPhase* createBroadPhase(const PxBroadPhaseDesc&, PxVulkanContext&);
    Bp::BroadPhase* createSceneBroadPhase(const PxSceneDesc&, PxVulkanContext&);
    bool hasBroadPhaseError(const Bp::BroadPhase&);
}
}
