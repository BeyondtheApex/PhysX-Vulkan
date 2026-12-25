// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumePoint.h"
#include "ParticleFem.h"

namespace physx { namespace vk {

// Record once per shared scene stream. Keep the prepared particle and
// volume buffers alive until the frame fence. Batches of one system must
// be consecutive to average its impulses over all participating volumes.
class VolumeParticles : public PxUserAllocated
{
    PX_NOCOPY(VolumeParticles)
    struct Solve
    {
        PxU32 n,tets,collisionTets,entries,slots,header,contacts,stage;
        PxU32 capacity,active,groups,materials,stride,scratch,row;
        float rest,relaxation;
    };
    struct Batch
    {
        PxU32 system,volume;
        Solve params;
    };
    Context& ctx;
    ComputePass find,response;
    PxArray<Batch> batches;
    PxArray<Buffer> models;
    PxArray<VkDescriptorSet> queries,sets;
    Buffer rows;
    void process(VkCommandBuffer,PxU32 i,PxU32 stage);
public:
    explicit VolumeParticles(Context& c):ctx(c),find(c),response(c) {}
    ~VolumeParticles();
    bool prepare(VkCommandBuffer,const VolumePairs::Body*,PxU32 count,const VolumeTime&,const ParticleFem*,PxU32 systems);
    bool active() const { return !batches.empty(); }
    const Buffer& contactStream() const { return rows; }
    bool solve(VkCommandBuffer,PxU32 iteration);
};
} }
