// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceLinks.h"
#include "ParticleFem.h"

namespace physx { namespace vk {
class SurfaceParticles final : public ComputePass
{
    struct Push
    {
        PxU32 n,capacity,live,groups,materials,stride,x,y,z;
        PxU32 batch,first,faces,rows,limit,clothDelta,particleDelta;
        float cell,dt,contact,rest,surfaceRest;
        PxU32 stage,row;
    };
    struct Batch { Push p; PxU32 system,first,end; };
    struct Pair { PxU32 first,faces; float contact,rest; };
    PxArray<Batch> batches;
    PxArray<VkDescriptorSet> sets;
    Buffer arena,upload;
    void dispatch(VkCommandBuffer,Push&,VkDescriptorSet,PxU32 stage,PxU32 count);
public:
    explicit SurfaceParticles(Context& context):ComputePass(context) {}
    ~SurfaceParticles() { arena.destroy(device); upload.destroy(device); }
    bool prepare(VkCommandBuffer,const SurfaceLinks::Body*,PxU32 count,PxU32 vertices,float dt,
                 Buffer& state,Buffer& control,const ParticleFem*,PxU32 systems);
    VkBuffer counters() const { return arena.handle; }
    bool active() const { return !batches.empty(); }
    bool solve(VkCommandBuffer,PxU32 iteration);
};
} }
