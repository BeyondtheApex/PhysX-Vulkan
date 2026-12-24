// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"

namespace physx { namespace vk {
class VolumeResponse final : public ComputePass
{
public:
    struct Push
    {
        PxU32 n,tets,m,collisionTets,entries;
        PxU32 stage,row,tgs,first;
        float rest,dt,bias;
    };
    explicit VolumeResponse(Context& context):ComputePass(context) {}
    static PxU64 inputBytes(const Push& p) { return 20ull*p.tets+4ull*(p.collisionTets+PxU64(p.entries)); }
    static PxU64 bufferBytes(const Push& p) { return 16+112ull*p.m; }
    bool prepare(VkCommandBuffer,const Buffer&,const Buffer&,const Buffer&,const Buffer&,const Push&);
    bool solve(bool first);
private:
    VkCommandBuffer command=VK_NULL_HANDLE;
    Push params={};
    void dispatch();
};
} }
