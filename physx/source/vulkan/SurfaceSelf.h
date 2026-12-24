// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceContact.h"
#include "SurfaceTopology.h"
namespace physx { namespace vk {
class SurfaceSelf final : public ComputePass
{
    struct Push
    {
        PxU32 n,tris,capacity,leaves,stage,first,count,row;
        float distance,filterSq;
    } p={};
    Buffer tree,upload,pairs,delta;
    SurfaceContact response;
    VkCommandBuffer target=VK_NULL_HANDLE;
    void dispatch(PxU32 stage,PxU32 count);
public:
    explicit SurfaceSelf(Context& c):ComputePass(c),response(c) {}
    ~SurfaceSelf();
    bool enabled() const { return p.capacity!=0; }
    bool build(VkCommandBuffer,PxU32 vertices,const SurfaceTopology&,PxU32 capacity,Buffer& status);
    void complete() { upload.destroy(device); }
    bool prepare(VkCommandBuffer,Buffer& state,Buffer& status,float dt,float offset,float filter);
    void update();
    bool solve(PxU32 steps);
};
} }
