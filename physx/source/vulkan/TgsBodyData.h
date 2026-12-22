// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace physx { namespace vk {
struct TgsVector { float x,y,z,w; };

// Internal storage layout, gathered in solver index order (including body zero).
// Input angular velocity is already in solver space. Inertia vectors are columns.
struct alignas(16) TgsBodyData
{
    TgsVector linear, angular;
    TgsVector rotation, deltaScale;
    TgsVector inertia0, inertia1, inertia2;
    TgsVector externalLinear, externalAngular;
    uint32_t locks, disableGravity, reserved0, reserved1;
    TgsVector motionLinear, motionAngular;
};
static_assert(sizeof(TgsBodyData)==192, "TGS body storage stride");
} }
