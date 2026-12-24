// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Context.h"
#include "foundation/PxArray.h"

namespace physx { namespace vk {
// Immutable for the lifetime of the recorded command buffer. The input
// consists of cooked topology and material constants only.
class SurfacePlan
{
    PX_NOCOPY(SurfacePlan)
    friend class SurfaceShell;
    friend class SurfaceMembrane;
    friend class SurfaceSimulation;
    Context& ctx;
    Buffer model,upload;
    PxArray<PxU32> ends;
    PxU32 vertices=0,units=0,copies=0;
public:
    explicit SurfacePlan(Context& context):ctx(context) { ctx.acquireReference(); }
    ~SurfacePlan();
    // A membrane partition has disjoint vertex triples. For a shell, output
    // slots forward to a later partition or to the final reduction by vertex.
    bool build(VkCommandBuffer,PxU32 n,PxU32 count,PxU32 numCopies,
               const void* data,PxU64 bytes,const PxU32* boundaries,PxU32 partitions);
    void complete() { upload.destroy(ctx.device); }
    PxU32 partitions() const { return ends.size(); }
};
} }
