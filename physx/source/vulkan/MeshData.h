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
    TgsVector shapePos,shapeRotation,localCenter; // shapePos.w = sphere radius, localCenter = scaled COM
    TgsVector meshPos,meshRotation,scale,scaleRotation;
    uint32_t meshBase,manager,meshShape,reserved;
};
struct MeshRange { uint32_t count,high,offset,reserved; };
struct MeshStatus
{
    uint32_t error,requiredLo,requiredHi,reserved;
    uint32_t groupsX,groupsY,groupsZ,pad; // VkDispatchIndirectCommand at byte 16
};
struct MeshCandidate
{
    uint32_t manager,triangle,rank,meshShape;
    uint32_t face,material,sourceFace,query;
};
struct SphereTriangle
{
    TgsVector normalDepth; // local to sphere, distance to sphere center
    uint32_t index,searchKey,deferredFeature,filteredIndex;
};
static_assert(sizeof(MeshQuery)==160 && sizeof(MeshCandidate)==32 && sizeof(MeshRange)==16 &&
              sizeof(MeshStatus)==32 && sizeof(MeshRecord)==16 && sizeof(SphereTriangle)==32,"Mesh midphase layout");
} }
