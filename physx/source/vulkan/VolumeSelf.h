// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeTree.h"

namespace physx { namespace vk {
class VolumeSelf final : public ComputePass
{
public:
    struct Push
    {
        PxU32 vertices,tets,nodes,edges;
        PxU32 pairs,row,capacity,flags;
        float distance,filterSq,tolerance;
    };
    explicit VolumeSelf(Context& context):ComputePass(context) {}
    static PxU64 inputBytes(const Push& p) { return 36ull*p.vertices+8ull*p.tets+8ull*p.pairs+4ull*p.flags; }
    static PxU64 outputBytes(const Push& p) { return 16+48ull*p.vertices; }
    bool detect(VkCommandBuffer command,const VolumeTree& tree,const Buffer& data,const Buffer& output,Push p);
};
} }
