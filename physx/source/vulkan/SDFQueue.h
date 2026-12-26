// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFTriangles.h"

namespace physx { namespace vk {
// One owner per submission stream. Wait for the previous recording before
// reusing or resizing it. The whole tree is traversed in one command buffer.
class SDFQueue final : public ComputePass
{
    SDFTriangles triangles,edited,teams;
    Buffer work,hits;
    PxU32 capacity=0,hitCapacity=0;
    struct Params
    {
        PxU32 stage,level,keys,blocks;
        PxU32 tiles,capacity,hitCapacity,roots,countWord;
    };
public:
    enum { eREGULAR=1, eMODIFIABLE=2 };
    explicit SDFQueue(Context& context):ComputePass(context),triangles(context),edited(context,true),teams(context,false,true) {}
    ~SDFQueue();
    bool reserve(PxU32 frontier,PxU32 contacts);
    // Pass back the status from a completed recording. A larger frontier
    // can uncover another shortage at a later depth. Each retry restarts
    // with the immutable roots, and must strictly increase a capacity.
    bool grow(const SdfQueueStatus& status,bool anticipate=false);
    // The caller supplies a valid packed atlas with a cleared status word.
    // On return the commands expose the queue header and compacted hits
    // to compute and transfer reads. Only consume [0,published) on success.
    // A nonzero countWord selects a device-produced active count within
    // pairs. In that case count bounds the allocation, not the dispatch.
    bool record(VkCommandBuffer target,const Buffer& atlas,PxU32 slots,
                const Buffer& roots,PxU32 count,const Buffer& pairs,PxU32 pairCount,PxU32 countWord=0,
                PxU32 kernels=eREGULAR);
    const Buffer& statusBuffer() const { return work; }
    const Buffer& contacts() const { return hits; }
};
} }
