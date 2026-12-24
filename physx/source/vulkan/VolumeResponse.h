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
        PxU32 slots=0; // compact directed contacts, zero for self slots indexed by vertex
    };
    explicit VolumeResponse(Context& context):ComputePass(context) {}
    static PxU64 inputBytes(const Push& p) { return 20ull*p.tets+4ull*((p.slots?2ull:1ull)*p.collisionTets+p.entries); }
    static PxU64 bufferBytes(const Push& p) { return 16+112ull*(p.slots?p.slots:p.m); }
    bool prepare(VkCommandBuffer,const Buffer&,const Buffer&,const Buffer&,const Buffer&,const Push&);
    void resume(VkCommandBuffer commands,float step,float bias)
    {
        command=commands;
        params.dt=step;
        params.bias=bias;
    }
    bool solve(bool first);
private:
    VkCommandBuffer command=VK_NULL_HANDLE;
    Push params={};
    void dispatch();
};
} }
