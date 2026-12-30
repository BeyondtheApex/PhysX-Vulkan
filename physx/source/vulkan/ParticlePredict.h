// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"

namespace physx { namespace vk {

struct ParticleGrid
{
    PxU32 capacity,groups,materials,materialStride; // stride in words
    PxU32 x,y,z,flags;
    float gx,gy,gz,dt;
    float cell;
    enum : PxU32 { eTGS=1,eFORCES_EACH_ITERATION=2,eDIFFUSE=4,eDIFFUSE_CONTACTS=8,eDISABLE_NEIGHBORS=16 };
};

// One set per concurrently recorded system. State has capacity-strided
// float4 arrays for position, velocity, origin and (regular only) delta.
// Metadata has a device count, then for regular particles phases, group
// mapping and material words in SDK order. Work starts with sticky status
// (caller clears), 3 reserved words, 12 float2 forces per regular particle,
// then count, grid hash and source index arrays at capacity stride.
class ParticlePredict : public ComputePass
{
    ComputePass order,neighbors,tiledNeighbors;
public:
    explicit ParticlePredict(Context& context) : ComputePass(context),order(context),neighbors(context),tiledNeighbors(context) {}
    // A workgroup can handle each sorted column on small grids. Retain the
    // original traversal for large capacities and very early count cutoffs.
    static constexpr bool useTiledNeighbors(PxU32 capacity,PxU32 limit)
    {
        return capacity<=1024 && limit>=8;
    }
    bool init();
    // Optional sorted output: 4 arrays of float4, phases, reverse map,
    // sorted key and index, then dense cell start and exclusive end.
    // Temporary sorting space aliases only unpublished sorted attributes.
    // Optional regular-particle neighborhood. When rest is set, append
    // capacity float4 rest positions to metadata, in original index order.
    // The result contains limit*capacity float2 impulses, the same number
    // of uint indices, and capacity counts. Columns use the live stride.
    struct Neighborhood
    {
        const Buffer& result;
        PxU32 limit;
        float solidRestOffset;
        bool rest;
        // Only for a private, freshly generated table whose sorted phases
        // remain immutable through all iterations. External neighborhood
        // buffers retain explicit initialization and full input validation.
        bool implicitFluidForces=false;
    };
    bool record(VkCommandBuffer target,const ParticleGrid&,const Buffer& state,
                const Buffer& metadata,const Buffer& work,const Buffer* ordered=nullptr,
                const Neighborhood* neighborhood=nullptr);
private:
    friend class ParticleSimulation;
    bool project(VkCommandBuffer,const ParticleGrid&,const Buffer& state,
                 const Buffer& metadata,const Buffer& work,const Buffer* ordered,
                 const Neighborhood* neighborhood,bool deferOrder);
    // Consume only the buffers and descriptor validated by project().
    void recordOrder(VkCommandBuffer,const ParticleGrid&,const Buffer& state,
                     const Buffer& metadata,const Buffer& work,const Buffer& ordered,
                     const Neighborhood* neighborhood);
};
} }
