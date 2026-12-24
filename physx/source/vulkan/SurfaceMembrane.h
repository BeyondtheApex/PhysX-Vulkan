// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "SurfacePlan.h"
namespace physx { namespace vk {
class SurfaceMembrane final : public ComputePass
{
    struct Push { PxU32 n,tris,start,count,row,tgs; float dt; } p={};
    const SurfacePlan* plan=nullptr;
    PxU32 next=0;
    VkCommandBuffer target=VK_NULL_HANDLE;
public:
    explicit SurfaceMembrane(Context& context):ComputePass(context) {}
    bool init();
    bool prepare(VkCommandBuffer,const SurfacePlan&,bool tgs,float dt,
                 Buffer& state,Buffer& multipliers,Buffer& status);
    bool partition(PxU32 end);
};
} }
