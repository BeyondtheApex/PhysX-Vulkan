// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"

namespace physx { namespace vk {

// Input is the predicted state, before the solver changes positions.
// Both counts remain on the device. Status is the first word of the
// prediction work bank. Errors are merged into the primary status.
class ParticleBounds : private ComputePass
{
    VkDescriptorSet alternate[3]={};
public:
    struct Input
    {
        const Buffer& state;
        const Buffer& metadata;
        const Buffer& work;
        PxU32 capacity;
    };
    // Caller registers one broad-phase leaf per system. Cache uses the
    // same indexed layout as recordShapeBroadPhase, not a dense scene list.
    struct Leaf
    {
        const Buffer& cache;
        const Buffer& status; // caller clears once before all systems
        PxU32 index;
    };
    explicit ParticleBounds(Context& context) : ComputePass(context) {}
    // [0] status, [1..6] PxBounds3, [7..9] center, then one unexpanded
    // PxBounds3 per tile. Empty main systems skip publication like CUDA.
    static PxU64 words(PxU32 main,PxU32 diffuse=0)
    {
        return 10+6*((PxU64(PxMax(main,diffuse))+1023)/1024);
    }
    // Reuse this system's pipeline to merge a later solve error into
    // the batch-wide status, before publishing any participating system.
    // Repeat with the same bindings after a callback. The original set
    // must remain immutable until its command buffer has finished.
    void repeatMerge(VkCommandBuffer);
    void merge(VkCommandBuffer,const Buffer& state,const Buffer& fluid,const Buffer& shared,const Buffer& scratch);
    bool record(VkCommandBuffer,const Input&,const Input* diffuse,bool tgs,bool speculative,
                float contactDistance,const Buffer& result,const Leaf* leaf=nullptr);
};
} }
