// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
namespace physx { namespace vk {
class SurfaceDamping final : public ComputePass
{
    struct Push { PxU32 n,tris,pairs,stage,row; float dt; } p={};
    VkCommandBuffer target=VK_NULL_HANDLE;
    void dispatch(PxU32 count);
public:
    explicit SurfaceDamping(Context& context):ComputePass(context) {}
    bool init();
    // State begins with positions and velocities. Model contains indices
    // then coefficients, ordered as triangles followed by hinge pairs.
    bool prepare(VkCommandBuffer,PxU32 n,PxU32 triangles,PxU32 pairs,float dt,
                 Buffer& state,const Buffer& model,Buffer& delta,Buffer& status);
    bool plane();
    bool bend();
    bool apply();
};
} }
