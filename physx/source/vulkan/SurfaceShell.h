// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "SurfacePlan.h"
namespace physx { namespace vk {
class SurfaceShell final : public ComputePass
{
    struct Push { PxU32 n,pairs,copies,flags,start,count,row,stage; float dt; PxU32 widths[3]; } p={};
    bool local=false;
    const SurfacePlan* plan=nullptr;
    PxU32 next=0;
    VkCommandBuffer target=VK_NULL_HANDLE;
public:
    explicit SurfaceShell(Context& context):ComputePass(context) {}
    bool init(const SurfacePlan* schedule=nullptr);
    bool solve();
    bool prepare(VkCommandBuffer,const SurfacePlan&,PxU32 flags,float dt,
                 Buffer& state,Buffer& work,Buffer& status);
    bool partition(PxU32 end);
    bool average();
private:
    void dispatch();
};
} }
