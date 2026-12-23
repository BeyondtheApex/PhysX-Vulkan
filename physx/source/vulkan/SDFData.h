// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "foundation/PxTransform.h"

namespace physx { namespace vk {
// Vertices have been scaled and transformed into the SDF shape frame.
// sub encodes the four-way subdivision path using GuTriangleRefinement.
struct SdfTriangle
{
    PxVec3 a; PxU32 face;
    PxVec3 b; PxU32 sub;
    PxVec3 c; PxU32 pair;
};
struct SdfPair
{
    PxVec3 scale; float distance;
    PxQuat rotation;
    PxQuat toB;
    PxVec3 offset; PxU32 slot;
    PxU32 mode,manager,pad[2];
    enum { eDUAL=0, eFLOOR=1, eREVERSE=2 };
};
struct SdfCandidate
{
    PxVec3 point; float separation;
    PxVec3 normal; PxU32 flags;
    enum { eNEAR=1, eHIT=2, eREFINE=4 };
};
struct SdfHit
{
    PxU32 root,sub,face,pair;
    SdfCandidate contact;
};
// Each frontier is ordered by root and then by subdivision path. Retain
// independent ranges per depth so a hit on a refined parent remains visible.
struct SdfLevel
{
    PxU32 groupsX,groupsY,groupsZ,count;
    PxU32 tilesX,tilesY,tilesZ,firstHit;
    PxU32 hits,children,nearCount,pad;
};
struct SdfQueueStatus
{
    enum { eWORK_OVERFLOW=8,eHIT_OVERFLOW=16,eLEVEL_OVERFLOW=32,eLEVELS=9 };
    PxU32 error,published,requiredWork,requiredHits;
    SdfLevel levels[eLEVELS];
};
static_assert(sizeof(SdfTriangle)==48 && sizeof(SdfPair)==80 && sizeof(SdfCandidate)==32,"SDF triangle ABI");
static_assert(sizeof(SdfHit)==48 && sizeof(SdfLevel)==48 && sizeof(SdfQueueStatus)==448,"SDF queue ABI");
} }
