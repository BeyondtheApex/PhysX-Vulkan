// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsBodyData.h"

namespace physx { namespace vk {
// Input order follows PxgContactManagerInput. Shape and transform indices
// are independent because multiple actors may reference the same shape.
struct alignas(16) PrimitivePair
{
    uint32_t shape0,shape1,transform0,transform1;
};
struct alignas(16) PrimitiveShape
{
    // Sphere r. Plane unused. Capsule half-height,r. Box half extents.
    float x,y,z;
    uint32_t type; // PxGeometryType
    uint32_t material,reserved[3];
};
struct alignas(16) PrimitiveMaterial
{
    float dynamicFriction,staticFriction,restitution,damping;
    uint32_t flags,frictionMode,restitutionMode,dampingMode;
};
struct alignas(16) PrimitiveTransform
{
    TgsVector rotation,positionDistance;
};
struct alignas(16) PrimitiveInstance
{
    // Local to the center of mass. UINT32_MAX selects a world-space pose.
    PrimitiveTransform pose;
    uint32_t node,reserved[3];
};
// One patch and up to two points per manager in the sphere kernel bucket.
// State packs the four bytes starting at PxsContactManagerOutput::allflagsStart.
// Initialize state for new pairs and keep it with the pair when reordering.
struct alignas(16) PrimitiveContact
{
    TgsVector points[2],normalRestitution;
    float staticFriction,dynamicFriction,damping,reserved;
    uint32_t material0,material1,flags,count;
    uint32_t state,touchChanged,patchChanged,pad;
};
static_assert(sizeof(PrimitivePair)==16 && sizeof(PrimitiveShape)==32 && sizeof(PrimitiveMaterial)==32 &&
              sizeof(PrimitiveTransform)==32 && sizeof(PrimitiveInstance)==48 &&
              sizeof(PrimitiveContact)==96,"primitive contact layout");
} }
