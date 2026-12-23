// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsContactData.h"

namespace physx { namespace vk {
// After the raw row pool, each D6 packet names its (possibly interleaved)
// joint descriptor and carries the unchanged SDK D6 constant block.
struct alignas(16) TgsD6Input
{
    uint32_t job, constraintId, ownerLo, ownerHi;
    uint32_t data[112];
};
static_assert(sizeof(TgsD6Input)==464,"D6 packet stride");
// Input storage consists of these descriptors followed by Px1DConstraint
// rows. The routed joint header's broken word names its descriptor until
// preprocessing resets the word. Body indices select TgsPrepBody frames.
struct alignas(16) TgsJointInput
{
    TgsVector anchorA,anchorB; // w: linear and angular break force
    TgsVector scales;          // PxConstraintInvMassScale order
    uint32_t first,count,flags,reserved;
};
static_assert(sizeof(TgsJointInput)==64,"joint input stride");
// A tagged 128-byte lane shares routing and row ownership with contact lanes.
// firstRow and units use the common 64-byte arena unit. The basis precedes
// tightly packed 96-byte rows, with at most 32 bytes of trailing padding.
struct alignas(16) TgsJointHeader
{
    enum : uint32_t { Joint=0x80000000u, Breakable=1, MaxRows=20 };
    uint32_t bodyA,bodyB,slab,flags;
    uint32_t outA,outB,firstRow,units;
    uint32_t reserved,count,broken,axisCount;
    TgsVector anchorA,anchorB; // w: scaled inverse mass
    TgsVector scales;          // angular scales, linear and angular break impulse
    TgsVector linearImpulse,angularImpulse;
    static constexpr uint32_t storage(uint32_t n) { return 2+(3*n+1)/2; }
};
struct alignas(16) TgsJointBasis
{
    TgsVector a[3],b[3]; // w: reciprocal response for A, initial error for B
    TgsVector reserved[2];
};
struct alignas(16) TgsJointRow
{
    enum : uint32_t { OutputForce=2, KeepBias=4, RotEq=8, OrthoTarget=16, Spring=32, Inequality=64, AccelerationSpring=128 };
    // TGS uses the four w fields for initial bias, bias scale, velocity
    // multiplier and target. PGS uses them for the reduced coefficients and
    // endpoint responses. In PGS the angular axes include sqrtInvInertia,
    // maxBias holds the initial relative speed and angularErrorScale plus
    // reserved[0..1] store the original A angular axis for force reporting.
    TgsVector linearA,linearB,angularA,angularB;
    float lower,upper,maxBias,angularErrorScale;
    uint32_t flags;
    float impulse;
    uint32_t reserved[2];
};
static_assert(sizeof(TgsJointHeader)==sizeof(TgsContactPatch) && sizeof(TgsJointBasis)==128 &&
              sizeof(TgsJointRow)==96 && TgsJointHeader::storage(20)*sizeof(TgsContactRow)==2048,
              "TGS 1D arena layout");
} }
