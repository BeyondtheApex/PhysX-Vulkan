// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsBodyData.h"

namespace physx { namespace vk {
// Indexed directly by transform-cache / broadphase handle. Vertex offsets
// are relative to the float4 array after the last shape in the same buffer.
struct alignas(16) RigidShape
{
    TgsVector rotation;
    float position[3];
    uint32_t node; // UINT32_MAX for a free slot or a non-rigid owner
    float minimum[3];
    uint32_t type;
    float maximum[3];
    uint32_t first;
    float scale[3];
    uint32_t vertices; // zero uses the SDK's transformed local bounds
    TgsVector scaleRotation;
};

struct alignas(16) RigidShapeResult
{
    TgsVector rotation;
    float position[3];
    uint32_t flags;
    float minimum[3],maximum[3];
    uint32_t updated, pendingBroadPhase;
};
static_assert(sizeof(RigidShape)==96 && sizeof(RigidShapeResult)==64,"rigid shape layout");
} }
