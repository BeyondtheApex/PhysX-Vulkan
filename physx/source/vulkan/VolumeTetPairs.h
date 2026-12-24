// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumePairs.h"
#include "PxDeformableAttachment.h"

namespace physx { namespace vk {
PxDeformableAttachment* createTetAttachment(const PxDeformableAttachmentData&);
void bindTetAttachments(NpDeformableVolume&,bool joined);
void orphanTetAttachments(NpDeformableVolume&);

// Batch all attachment handles for each unordered pair of simulation meshes.
// Each direction writes one actor's external corrections. Both read the same
// unmodified positions until every batch completes.
class VolumeTetPairs final : public ComputePass, public PxUserAllocated
{
    struct Batch { PxU32 a,b,first,count; };
    struct Push { PxU32 n,other,first,count,row,flip; };
    PxArray<Batch> batches;
    PxArray<VkDescriptorSet> sets;
    PxArray<PxU64> revisions;
    Buffer data,upload;
    bool dirty=true;
    using Body=VolumePairs::Body;
    bool stage(VkCommandBuffer,const Body*,PxU32 count);
public:
    explicit VolumeTetPairs(Context& context):ComputePass(context) {}
    ~VolumeTetPairs() { data.destroy(device); upload.destroy(device); }
    void invalidate() { dirty=true; }
    bool prepare(VkCommandBuffer,const Body*,PxU32 count);
    bool project(VkCommandBuffer,const Body*,PxU32 count);
    void complete() { dirty=false; upload.destroy(device); }
};
} }
