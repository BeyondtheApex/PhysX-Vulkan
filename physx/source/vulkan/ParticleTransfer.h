// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticlePredict.h"

namespace physx { namespace vk {

// Borrowed SDK allocations. Null rest is legal even with eUPDATE_RESTPOSITION.
struct ParticleSlice
{
    PxU32 id,capacity,count,flags;
    Buffer positions,velocities,phases,rest;
};

// One per in-flight system. Keep the last successful slot alive as the
// source of clean attributes. Failed submissions must not rotate slots or
// acknowledge application flags. No CPU mapping of particle data is needed.
class ParticleTransfer : private ComputePass
{
    struct Entry
    {
        PxU32 id,first,count;
        bool rest;
    };
    PxArray<Entry> byId;
    PxArray<PxU32> offsets;
    PxArray<VkDescriptorSet> sets;
    VkCommandBuffer target=VK_NULL_HANDLE;
    Buffer flat,meta;
    PxU32 stride=0,restBase=0;
    const Entry* find(PxU32 id) const;
public:
    explicit ParticleTransfer(Context& context) : ComputePass(context) {}
    // The destination must be separate from the previous flat arrays.
    // Supply regular buffers followed by particle-and-diffuse buffers.
    // Optional onBegin output contains previous->count() positions and
    // velocities, packed with live rather than capacity stride.
    bool gather(VkCommandBuffer commands,const ParticleGrid&,const Buffer& state,
                const Buffer& metadata,const Buffer& status,const ParticleSlice* inputs,
                PxU32 num,const ParticleTransfer* previous=nullptr,const Buffer* callbackMotion=nullptr);
    // After the prediction fence the solver can share its own status.
    bool resume(VkCommandBuffer,const Buffer& status,const ParticleSlice*,PxU32);
    void publish();
    PxU32 offset(PxU32 index) const { return offsets[index]; }
    PxU32 count() const { return offsets.back(); }
    PxU32 offsetById(PxU32 id,PxU32 fallback) const
    {
        const Entry* entry=find(id);
        return entry?entry->first:fallback;
    }
};
} }
