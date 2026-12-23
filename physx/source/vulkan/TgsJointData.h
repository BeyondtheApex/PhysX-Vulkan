// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsContactData.h"

namespace physx { namespace vk {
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
    enum : uint32_t { OutputForce=2, KeepBias=4, OrthoTarget=16, Spring=32, Inequality=64 };
    TgsVector linearA,linearB,angularA,angularB; // w: initial bias, bias scale, velocity multiplier, target
    float lower,upper,maxBias,angularErrorScale;
    uint32_t flags;
    float impulse;
    uint32_t reserved[2];
};
static_assert(sizeof(TgsJointHeader)==sizeof(TgsContactPatch) && sizeof(TgsJointBasis)==128 &&
              sizeof(TgsJointRow)==96 && TgsJointHeader::storage(20)*sizeof(TgsContactRow)==2048,
              "TGS 1D arena layout");
} }
