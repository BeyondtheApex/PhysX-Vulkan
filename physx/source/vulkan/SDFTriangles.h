// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "SDFData.h"

namespace physx { namespace vk {
class SDFTriangles final : public ComputePass
{
    friend class SDFQueue;
    const bool modifiable,team;
    struct Params { PxU32 count,pairs,slots,width,level,keys; };
    bool prepare(const Buffer& atlas,PxU32 slots,const Buffer& jobs,PxU32 count,
                 const Buffer& pairs,PxU32 pairCount,const Buffer& output);
public:
    explicit SDFTriangles(Context& context,bool edit=false,bool parallel=false):
        ComputePass(context),modifiable(edit),team(parallel && !edit) {}
    bool init();
    // Caller owns barriers, lifetime and the atlas header. Clear atlas[0]
    // before recording and discard the batch if the GPU sets any error bit.
    bool record(VkCommandBuffer target,const Buffer& atlas,PxU32 slots,
                const Buffer& jobs,PxU32 count,const Buffer& pairs,PxU32 pairCount,const Buffer& output);
};
} }
