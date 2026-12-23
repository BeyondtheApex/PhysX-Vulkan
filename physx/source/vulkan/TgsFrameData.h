// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsPrepData.h"
#include <cstddef>

namespace physx { namespace vk {
// Same 14-vector payload as PxgBodySim, including the packed pair of uint16
// flags. Keep it independent of the CUDA headers in the Vulkan build.
struct alignas(16) TgsBodySim
{
    TgsVector linearMass, angularClamp, limitsDamping, inverseInertiaThreshold;
    TgsVector sleepLinearFreeze, sleepAngularScale, thresholds;
    TgsVector rotation, position, actorRotation, actorPositionImpulse;
    uint32_t articulation, flags;
    uint16_t locks, disableGravity;
    float slop;
    TgsVector externalLinear, externalAngular;
};

// Node IDs are sparse. Interactions and island touches are inputs, solverIndex
// is rebuilt each frame. When requested, velocity deltas are consumed during
// integration and their accelerations replace the two velocity snapshots.
struct alignas(16) TgsNode
{
    uint32_t solverIndex, interactions, staticTouches, reserved;
    union { TgsVector previousLinear, linearAcceleration; };
    union { TgsVector previousAngular, angularAcceleration; };
};

struct alignas(16) TgsBodySlot
{
    uint32_t node, bodyFlags;
    float reportThreshold;
    uint32_t reserved;
    float wakeCounter;
    uint32_t sleepFlags, interactions, staticTouches;
};

static_assert(sizeof(TgsBodySim)==224 && offsetof(TgsBodySim,locks)==184 &&
              sizeof(TgsNode)==48 && sizeof(TgsBodySlot)==32, "TGS scene storage layout");
} }
