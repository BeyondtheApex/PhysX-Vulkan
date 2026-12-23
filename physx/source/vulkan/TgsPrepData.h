// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsContactData.h"

namespace physx { namespace vk {
// Solver-indexed body data before mass scaling. The angular velocity and pose
// are in world space, not the scaled velocity and delta pose used by TgsBodies.
struct alignas(16) TgsPrepBody
{
    TgsVector position, rotation; // position.w indicates speculative CCD
    TgsVector linearMass, angularClamp;
    TgsVector inertia0, inertia1, inertia2;
    float maxImpulse, slop;
    uint32_t kinematic, kinematicLocks;
};
// A TgsJointHeader::Joint tag selects a joint instead of contact points.
// count is the raw 1D row count and jointIndex selects a TgsJointInput.
struct alignas(16) TgsManifold
{
    uint32_t bodyA, bodyB; // UINT32_MAX bodyA denotes padding in pre-routed streams
    union { uint32_t slab, partition; };
    uint32_t flags;
    union { uint32_t outA, entry; };
    uint32_t outB, firstRow, count;
    uint32_t firstPoint, firstPrevious, previousCount;
    union { uint32_t patchIndex, jointIndex; };
    TgsVector normalRestitution;
    TgsVector material; // rest distance, static friction, dynamic friction, damping
    TgsVector scales;   // linear A, angular A, linear B, angular B
    float torsionRadius, minRadius;
    uint32_t writeback, manager; // manager is read only for a PrimitiveRange
};
struct alignas(16) TgsPoint
{
    TgsVector positionSeparation, targetImpulse;
};
struct alignas(16) TgsFrictionCache
{
    TgsVector normalA, normalB, localA[2], localB[2], world[2];
    uint32_t count, broken, id0, id1;
    uint32_t patchIndex, writeback, reserved0, reserved1;
};
static_assert(sizeof(TgsPrepBody)==128 && sizeof(TgsManifold)==112 && sizeof(TgsPoint)==32 &&
              sizeof(TgsFrictionCache)==160, "TGS preparation layout");
} }
