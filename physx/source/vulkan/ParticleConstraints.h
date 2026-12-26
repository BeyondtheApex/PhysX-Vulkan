// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticlePrimitives.h"
#include "ParticleDensity.h"

namespace physx { namespace vk {

// Device input. Node entries contain first body slot, count, first spatial
// matrix (UINT_MAX for regular bodies), reserved. Slot zero is static.
// Each slot stores center/inverse mass, three inverse square root inertia
// columns (first column w contains the linear lock mask as bits), solver
// linear/angular velocities and linear/angular motion over the frame.
// Link responses follow all slots, six columns of six floats per link.
struct ParticleConstraintBatch
{
    Buffer bodies,rows;
    PxU32 nodes,slots,links;
    static PxU64 bodyWords(PxU32 nodes,PxU32 slots,PxU32 links)
    { return 4ull*nodes+32ull*slots+36ull*links; }
    // Status, local failures, contact count, reserved. Each row has five
    // constraint vectors, particle/slot/node/link, two force histories,
    // particle correction, linear/count and angular body response.
    // Two permutations, tile histograms, then ten words per slot:
    // [begin,end), signed linear response/count, angular response/pad.
    static PxU64 responses(PxU32 limit) { return 4ull+42ull*limit+16*((PxU64(limit)+127)/128); }
    static PxU64 words(PxU32 limit,PxU32 slots) { return responses(limit)+10ull*slots; }
};

// Shared only within one batch and fence. The staged table keeps the
// previous frame intact. Each iteration starts with zero raw sums.
struct ParticleBodyIteration
{
    // The island builds its table in scratch directly. In that mode
    // staged is empty and only the raw sums are written by constraints.
    Buffer staged,sums;
    static PxU64 sumWords(PxU32 slots) { return 8ull*slots; }
};

class ParticleConstraints : private ComputePass
{
    friend class ParticleDensity;
    void iterateBank(VkCommandBuffer,bool,bool,bool,bool);
    VkDescriptorSet sets[5]={};
    enum : PxU32 { outputOnly,exclusive,accumulateShared,finishShared };
    PxU32 mode=exclusive;
    struct Push
    {
        PxU32 stage,width,n,live,limit,base,nodes,slots,links,groups,materials,stride,tgs,velocity;
        float dt,coefficient,rest;
        PxU32 tiles,pass,applyVelocity,capturePGS;
        float staticCoefficient;
        PxU32 hasSurfaces;
    } p={};
    void dispatch(VkCommandBuffer,VkDescriptorSet,PxU32,PxU32);
public:
    enum : PxU32 { invalid=0x04000000 };
    explicit ParticleConstraints(Context& ctx_):ComputePass(ctx_) {}
    bool prepare(VkCommandBuffer,const ParticlePrimitiveBatch&,const ParticleConstraintBatch&,
                 const ParticleGrid&,PxU32 live,const ParticleIteration&,float rest,const Buffer& ordered,
                 const Buffer& metadata,const Buffer& state,const Buffer& work,const Buffer& fluid,
                 const ParticleBodyIteration* shared=nullptr,const Buffer* status=nullptr,bool last=false);
    // One pass per system and fence. All buffers are unpublished until
    // status is checked. Body velocities are sampled anew each iteration.
    // Only the last contributor advances the staged body velocities.
    void iterate(VkCommandBuffer,bool velocityIteration,bool applyVelocity=false,bool lastPosition=false);
    void publishBodies(VkCommandBuffer);
};
} }
