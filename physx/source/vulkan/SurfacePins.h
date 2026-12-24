// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceMotion.h"
#include "PxDeformableAttachment.h"
namespace physx {
class NpDeformableSurface;
namespace vk {
PxDeformableAttachment* createSurfacePin(const PxDeformableAttachmentData&);
void orphanSurfacePins(NpDeformableSurface&);
class SurfacePins final : public ComputePass
{
    struct Push { PxU32 n,count,row,stage; float dt,bias; PxU32 tgs,refs; } p={};
    Buffer data,delta;
    void dispatch(VkCommandBuffer,PxU32 stage,PxU32 count);
public:
    explicit SurfacePins(Context& context):ComputePass(context) {}
    ~SurfacePins() { data.destroy(device); delta.destroy(device); }
    bool prepare(VkCommandBuffer,NpDeformableSurface&,const SurfaceTime&,Buffer&,Buffer&);
    void project(VkCommandBuffer);
};
} }
