// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsBodyData.h"

namespace physx { namespace vk {
// One patch per batch lane. Each 32-lane tile reads the two 96-vector
// velocity blocks of its batch. Unused lanes have bodyA == UINT32_MAX.
// In the contact buffer, all patches precede the variable-length row pool.
struct alignas(16) TgsContactPatch
{
    uint32_t bodyA, bodyB, slab, flags;
    uint32_t outA, outB, firstRow, normalCount;
    uint32_t frictionCount, broken, reserved0, reserved1;
    TgsVector mass;       // inverse masses A/B, angular dominance A/B
    TgsVector normal;     // w = static friction
    TgsVector tangent0;   // w = dynamic friction
    TgsVector tangent1;   // w = torsional friction scale
    TgsVector bias;       // penetration limit, restitution*dt, response scale, friction bias
};
struct alignas(16) TgsContactRow
{
    TgsVector ra;         // w = compliance coefficient for normals, initial error for friction
    TgsVector rb;         // w = target velocity
    float responseA, responseB, impulse, separation;
    float maxImpulse, bias, reserved0, reserved1;
};
static_assert(sizeof(TgsContactPatch)==128 && sizeof(TgsContactRow)==64, "TGS contact storage layout");
} }
