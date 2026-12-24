// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"

namespace physx { namespace vk {

// Input contains the initial quaternion and five uint4 rows per collision
// tet (indices, three rest columns and Young's modulus / Poisson ratio).
// Candidate arrays contain quaternions, packed PxMat33s and coefficients.
class VolumeStress final : public ComputePass
{
    struct Push { PxU32 count,vertices,offset,stage,row; } p={};
    VkCommandBuffer recording=VK_NULL_HANDLE;
    const Buffer* positions=nullptr;
    void dispatch();
public:
    explicit VolumeStress(Context& context):ComputePass(context) {}
    static PxU64 inputBytes(PxU32 count) { return 16+80ull*count; }
    static PxU64 outputBytes(PxU32 count) { return 56ull*count; }
    bool predict(VkCommandBuffer,PxU32 count,PxU32 vertices,PxU32 offset,
                 const Buffer& input,const Buffer& state,const Buffer& candidate,const Buffer& status);
    void resume(VkCommandBuffer commands) { recording=commands; }
    bool evaluate(PxU32 offset);
};
} }
