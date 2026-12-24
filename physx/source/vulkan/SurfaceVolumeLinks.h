// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceLinks.h"
#include "VolumePairs.h"

namespace physx { namespace vk {
PxDeformableAttachment* createSurfaceVolumeAttachment(const PxDeformableAttachmentData&,PxU32 volumeIndex);
void bindSurfaceVolumeLinks(NpDeformableSurface&,bool joined);
void bindSurfaceVolumeLinks(NpDeformableVolume&,bool joined);
void orphanSurfaceVolumeLinks(NpDeformableSurface&);
void orphanSurfaceVolumeLinks(NpDeformableVolume&);

// All surfaces share one vertex range in the collision pool. Volume motion
// retains one state and external-delta range per body. Each endpoint is
// projected from the same pair of snapshots before either endpoint moves.
class SurfaceVolumeLinks final : public ComputePass, public PxUserAllocated
{
    struct Batch { PxU32 volume,first,count; };
    struct Push { PxU32 n,other,first,count,row,flip; };
    struct Apply { PxU32 n,count,row,stage; float dt; } apply={};
    PxArray<Batch> batches;
    PxArray<VkDescriptorSet> sets;
    Buffer data,delta;
    ComputePass finish;
public:
    explicit SurfaceVolumeLinks(Context& c):ComputePass(c),finish(c) {}
    ~SurfaceVolumeLinks() { data.destroy(device); delta.destroy(device); }
    bool prepare(VkCommandBuffer,const SurfaceLinks::Body*,PxU32 surfaces,PxU32 vertices,float dt,Buffer&,Buffer&,
                 const VolumePairs::Body*,PxU32 volumes);
    bool active() const { return !batches.empty(); }
    void project(VkCommandBuffer,const VolumePairs::Body*);
};
} }
