// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace physx { namespace vk {
// Touch changes precede patch changes. Both lists are stable in bucket
// order. A slot is relative to the submitted manager table, never a pointer.
struct ContactChangeHeader
{
    uint32_t status, pairs, touches, total;
    uint32_t active, points, reserved0, reserved1;
};
struct ContactChange
{
    uint32_t slot;
    uint8_t patches,previous,status,unused; // PxsContactManagerOutputCounts
};
struct ActiveContact
{
    uint32_t slot,firstPoint;
};
// Manager-indexed device offsets. Consumers can locate the same compact
// contact and force spans regardless of solver or host manager ordering.
struct ContactLocation
{
    uint32_t patch,firstPoint,state,count;
};
static_assert(sizeof(ContactChangeHeader)==32 && sizeof(ContactChange)==8 && sizeof(ActiveContact)==8 &&
              sizeof(ContactLocation)==16,
              "contact change stream layout");
} }
