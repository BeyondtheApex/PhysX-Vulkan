// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"

namespace physx { namespace vk {
struct SurfaceTime
{
    enum Flag : PxU32 { Tgs=1, Adaptive=2, EveryStep=4, DisableGravity=8, Average=16 };
    PxU32 n,flags,steps,reserved;
    float gx,gy,gz,dt;
    float damping,limit,rest,offset;
    float settle,sleep,drag,reset;
};
struct SurfaceStatus
{
    PxU32 error,active;
    float sweep;
    PxU32 update,vt,ee;
    float wake;
    PxU32 changed;
};
class SurfaceMotion final : public ComputePass
{
    struct Push { SurfaceTime time; PxU32 stage,row,forced; float step; } p={};
    VkCommandBuffer target=VK_NULL_HANDLE;
    VkBuffer status=VK_NULL_HANDLE;
    PxU32 remaining=0;
    bool pending=false;
    void dispatch(PxU32 stage);
public:
    explicit SurfaceMotion(Context& context):ComputePass(context) {}
    bool init();
    // Record into unpublished working buffers. The caller must check error
    // and discard all work for the scene if any device stage failed.
    bool sweep(VkCommandBuffer,const SurfaceTime&,Buffer& state,Buffer& control);
    bool prepare(VkCommandBuffer,const SurfaceTime&,Buffer& state,Buffer& control);
    bool bounds(PxU32 updates,Buffer& control);
    bool advance(bool forcePairs);
    bool updateHistory();
    bool finalize();
};
} }
