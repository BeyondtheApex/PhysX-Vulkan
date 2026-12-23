// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsFrame.h"

namespace physx { namespace vk {
// Per interaction, not per patch. Indices address this frame only. The GPU
// never receives ShapeInteraction pointers, including across pool reuse.
struct ThresholdJob
{
    PxU32 first,patches,manager,previous;
};
struct ThresholdEvent
{
    PxU32 manager,node0,node1,exceeded;
    float impulse,limit,total;
    PxU32 reserved;
};
struct ThresholdHeader { PxU32 error,count,reserved[2]; };
static_assert(sizeof(ThresholdJob)==16 && sizeof(ThresholdHeader)==16 && sizeof(ThresholdEvent)==32,"threshold ABI");

struct ThresholdStream
{
    const Buffer& scene;  // TgsBodySlot[] follows the sparse scene
    const Buffer& source; // TgsManifold[] follows TgsPrepBody[]
    const Buffer& cache;  // normal impulses at forceOffset
    Buffer& scratch;
    Buffer& packet; // upload jobs, then download header and compact events
    PxU32 capacity,bodies,entries,managers,jobs,forceCount;
    VkDeviceSize forceOffset;
    float dt;
    // Mixed scenes supply solver-indexed slots and a compact copy of
    // selected manifolds with neither sparse-scene nor prep-body prefix.
    bool compact=false;
    static VkDeviceSize scratchBytes(PxU32 n) { return 16+VkDeviceSize(n)*80; }
    static VkDeviceSize packetBytes(PxU32 n) { return 16+VkDeviceSize(n)*sizeof(ThresholdEvent); }
};
class ForceThreshold final : public ComputePass
{
    struct Params
    {
        PxU32 slots,bodies,entries,managers;
        PxU32 jobs,firstForce,forceCount,width;
        PxU32 stage,src,dst,run;
        float dt;
        PxU32 manifoldBase;
    };
public:
    explicit ForceThreshold(Context& ctx) : ComputePass(ctx) {}
    bool init();
    // After solver writeback in the same command buffer. No queue wait.
    bool record(VkCommandBuffer target,const ThresholdStream& s);
};
} }
