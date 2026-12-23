// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "foundation/PxTransform.h"

namespace physx { namespace vk {
// Scaled vertices in the SDF shape frame, except eREVERSE_LOCAL where
// the two inverse transforms need the original scaled source vertices.
// sub encodes the four-way subdivision path using GuTriangleRefinement.
struct SdfTriangle
{
    PxVec3 a; PxU32 face;
    PxVec3 b; PxU32 sub;
    PxVec3 c; PxU32 pair;
};
struct SdfRange { PxU32 first,count; };
struct SdfPair
{
    PxVec3 scale; float distance;
    PxQuat rotation;
    PxQuat toB;
    PxVec3 offset; PxU32 slot;
    PxU32 mode,manager;
    SdfRange roots;
    enum { eDUAL=0, eFLOOR=1, eREVERSE=2, eREVERSE_LOCAL=3 };
};
// The direction descriptors occupy the first part of the GPU job buffer.
// They are followed by one source per direction, then a frame per manager.
struct SdfSource
{
    PxVec3 scale; PxU32 base;
    PxQuat rotation;
};
struct SdfFrame
{
    PxQuat rotation;
    PxVec3 position; PxU32 flip;
    PxU32 manager,material0,material1,seed;
    SdfRange directions,roots;
};
static_assert(sizeof(SdfSource)==32 && sizeof(SdfFrame)==64,"SDF mesh assembly ABI");
struct SdfOverlap
{
    enum { eDISTANT=0, eCLOSE=1, eOVERLAP=2, eUNRESOLVED=3, eINVALID=4 };
    PxU32 state;
    float lower,upper;
    PxU32 localRoot;
};
static_assert(sizeof(SdfOverlap)==16,"SDF GJK result ABI");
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
    enum { eWORK_OVERFLOW=8,eHIT_OVERFLOW=16,eLEVEL_OVERFLOW=32,eINVALID_PAIR=64,eINVALID_MESH=128,
           eROOT_OVERFLOW=256,eLEVELS=9 };
    PxU32 error,published,requiredWork,requiredHits;
    SdfLevel levels[eLEVELS];
};
static_assert(sizeof(SdfTriangle)==48 && sizeof(SdfPair)==80 && sizeof(SdfCandidate)==32,"SDF triangle ABI");
static_assert(sizeof(SdfHit)==48 && sizeof(SdfLevel)==48 && sizeof(SdfQueueStatus)==448,"SDF queue ABI");
} }
