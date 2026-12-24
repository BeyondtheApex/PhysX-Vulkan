// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "PxDeformableAttachment.h"

namespace physx {
class NpDeformableSurface;
namespace vk {
PxDeformableAttachment* createSurfaceAttachment(const PxDeformableAttachmentData&);
void bindSurfaceAttachments(NpDeformableSurface&,bool joined);
void orphanSurfaceAttachments(NpDeformableSurface&);
class SurfaceLinks final : public ComputePass
{
    struct Push { PxU32 n,count,row,stage; float dt; } p={};
    PxArray<PxU64> revisions;
    Buffer data,upload,delta;
    bool dirty=true;
    void dispatch(VkCommandBuffer,PxU32 stage,PxU32 count);
public:
    struct Body { NpDeformableSurface* actor; PxU32 base; const float* contact=nullptr; };
    explicit SurfaceLinks(Context& context):ComputePass(context) {}
    ~SurfaceLinks() { data.destroy(device); upload.destroy(device); delta.destroy(device); }
    bool prepare(VkCommandBuffer,const Body*,PxU32 count,PxU32 n,float dt,Buffer&,Buffer&);
    bool active() const { return p.count!=0; }
    void project(VkCommandBuffer);
    void complete() { dirty=false; upload.destroy(device); }
};
} }
