// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFTriangles.h"

namespace physx { namespace vk {
// One owner per submission stream. Wait for the previous recording before
// reusing or resizing it. The whole tree is traversed in one command buffer.
class SDFQueue final : public ComputePass
{
    SDFTriangles triangles;
    Buffer work,hits;
    PxU32 capacity=0,hitCapacity=0;
    struct Params
    {
        PxU32 stage,level,keys,blocks;
        PxU32 tiles,capacity,hitCapacity,roots;
    };
public:
    explicit SDFQueue(Context& context):ComputePass(context),triangles(context) {}
    ~SDFQueue();
    bool reserve(PxU32 frontier,PxU32 contacts);
    // Pass back the status from a completed recording. A larger frontier
    // can uncover another shortage at a later depth. Each retry restarts
    // with the immutable roots, and must strictly increase a capacity.
    bool grow(const SdfQueueStatus& status);
    // The caller supplies a valid packed atlas with a cleared status word.
    // On return the commands expose the queue header and compacted hits
    // to compute and transfer reads. Only consume [0,published) on success.
    bool record(VkCommandBuffer target,const Buffer& atlas,PxU32 slots,
                const Buffer& roots,PxU32 count,const Buffer& pairs,PxU32 pairCount);
    const Buffer& statusBuffer() const { return work; }
    const Buffer& contacts() const { return hits; }
};
} }
