// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsBodyData.h"

namespace physx { namespace vk {
struct alignas(16) MeshRecord { uint32_t x,y,z,w; };

// Queries are already compacted to pairs that need new contacts. min/max
// are world bounds from the transform cache, before contact inflation.
struct alignas(16) MeshQuery
{
    TgsVector minimum,maximum; // w = shape and mesh contact distances
    TgsVector shapePos,shapeRotation,localCenter; // scaled shape COM
    TgsVector meshPos,meshRotation,scale,scaleRotation;
    uint32_t meshBase,manager,meshShape,reserved;
};
struct MeshRange { uint32_t count,high,offset,reserved; };
struct MeshStatus { uint32_t error,requiredLo,requiredHi,reserved; };
struct MeshCandidate
{
    uint32_t manager,triangle,rank,meshShape;
    uint32_t face,material,sourceFace,reserved;
};
static_assert(sizeof(MeshQuery)==160 && sizeof(MeshCandidate)==32 && sizeof(MeshRange)==16 &&
              sizeof(MeshStatus)==16 && sizeof(MeshRecord)==16,"Mesh midphase layout");
} }
