// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceMotion.h"
#include "foundation/PxArray.h"
#include "foundation/PxVec4.h"
#include "PxDeformableAttachment.h"
namespace physx {
class NpDeformableSurface;
class NpScene;
namespace vk {
PxDeformableAttachment* createSurfacePin(const PxDeformableAttachmentData&);
void orphanSurfacePins(NpDeformableSurface&);
class SurfacePins final : public ComputePass
{
    struct Push
    {
        PxU32 n,count,row,stage;
        float dt,bias;
        PxU32 tgs,refs,first,planes,slots;
        float pen;
    } p={};
    struct Plane { PxVec4 origin,rotation; float friction; PxU32 mode; float rest,pad; };
    PxArray<Plane> planes;
    PxArray<float> coefficients;
    bool dirty=true;
    Buffer data,delta;
    void dispatch(VkCommandBuffer,PxU32 stage,PxU32 count);
public:
    explicit SurfacePins(Context& context):ComputePass(context) {}
    ~SurfacePins() { data.destroy(device); delta.destroy(device); }
    bool capture(NpScene&,NpDeformableSurface&,const PxArray<float>&);
    bool prepare(VkCommandBuffer,NpDeformableSurface&,const SurfaceTime&,Buffer&,Buffer&);
    void publish() { if(p.planes) dirty=false; }
    void project(VkCommandBuffer);
};
} }
