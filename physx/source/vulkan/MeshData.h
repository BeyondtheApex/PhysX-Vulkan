// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsBodyData.h"

namespace physx { namespace vk {
struct alignas(16) MeshRecord { uint32_t x,y,z,w; };

// Each query has a stable manager ID independent of its dispatch slot. min/max
// are world bounds from the transform cache, before contact inflation.
struct alignas(16) MeshQuery
{
    TgsVector minimum,maximum; // w = shape and mesh contact distances
    TgsVector shapePos,shapeRotation; // shapePos.w = radius or polytope PCM margin
    float localCenter[3]; // scaled COM
    uint32_t previousBasePlusOne; // zero if the geometry has not moved in storage
    TgsVector meshPos,meshRotation,scale,scaleRotation; // meshPos.w = capsule half height, scale.w = field flags
    uint32_t sphereMaterial,meshMaterial,flip,initialState;
    uint32_t meshBase,manager,meshShape,cacheSlot; // previous query index + 1, zero on creation or reset
    float polyScale[3]; // box half extents or convex mesh scale
    uint32_t hull; // 0 rounded, UINT32_MAX box, otherwise geometry base plus one
    TgsVector polyRotation;
};
struct MeshRange { uint32_t count,high,offset,reusedSlot; };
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
    TgsVector normalDepth; // primitive-local normal, minimum core distance
    uint32_t index,searchKey,deferredFeature,filteredIndex;
};
struct SpherePoint
{
    TgsVector normalDepth;
    float x,y,z; // point B in mesh shape space, capsule anchors are stored separately
    uint32_t face;
};
struct SphereManifold
{
    TgsVector relativePos,relativeQ; // relativePos.w carries the half height for cache validation
    SpherePoint points[24]; // four patches, six slots each
    uint32_t counts[4];
    uint32_t patches,manager,meshBase;
    float radius;
    uint32_t state,touchChanged,patchChanged,contacts;
};
struct SphereReport
{
    MeshRecord patches[16]; // PxContactPatch[4]
    TgsVector points[24]; // PxContact[24]
    uint32_t forcesAndFaces[48]; // contacts forces followed immediately by contacts face indices
};
static_assert(sizeof(SphereReport)==52*16 && sizeof(SphereManifold)==53*16 && sizeof(SpherePoint)==32,"Sphere manifold layout");
static_assert(sizeof(MeshQuery)==208 && sizeof(MeshCandidate)==32 && sizeof(MeshRange)==16 &&
              sizeof(MeshStatus)==32 && sizeof(MeshRecord)==16 && sizeof(SphereTriangle)==32,"Mesh midphase layout");
} }
