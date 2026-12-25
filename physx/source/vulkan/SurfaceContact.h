// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
namespace physx { namespace vk {
class SurfaceContact final : public ComputePass
{
    struct Push { PxU32 n,base,capacity,edge,stage,row; float dt; PxU32 peak; } p={};
    VkBuffer indirect=VK_NULL_HANDLE;
    VkCommandBuffer target=VK_NULL_HANDLE;
    PxU32 slots=0,workspace=0;
    void dispatch(PxU32 stage);
public:
    explicit SurfaceContact(Context& context):ComputePass(context) {}
    static PxU64 scratch(PxU32 n,PxU32 capacity) { return 20ull*n+24ull*capacity; }
    bool init();
    // Bind concatenated vertex state and candidate pairs. The pair count
    // lives in SurfaceStatus and never needs a host round trip.
    bool prepare(VkCommandBuffer,PxU32 n,float dt,Buffer& state,Buffer& pairs,
                 Buffer& delta,Buffer& status,bool trackPeak=false);
    bool count(bool edges,PxU32 base,PxU32 capacity);
    bool solve();
    bool apply();
};
} }
