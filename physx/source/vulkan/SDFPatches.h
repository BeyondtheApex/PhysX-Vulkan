// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFMeshes.h"

namespace physx { namespace vk {
// Record after the mesh queue. Keep the hits and descriptor stream alive
// through the last consumer. Only expose patches if the global error is zero.
class SDFPatches final : public ComputePass
{
    struct Params
    {
        PxU32 managers,directions,width,capacity,stage,maxHits;
        float bias;
    };
    Buffer output;
    VkDeviceSize used=0;
public:
    explicit SDFPatches(Context& context):ComputePass(context) {}
    ~SDFPatches() { output.destroy(device); }
    bool init();
    bool record(VkCommandBuffer cmd,const SDFMeshes& meshes,const SDFQueue& queue,float toleranceLength);
    bool record(VkCommandBuffer cmd,const Buffer& status,const Buffer& hits,const Buffer& pairs,
                PxU32 managers,PxU32 directions,float toleranceLength);
    const Buffer& result() const { return output; }
    VkDeviceSize resultBytes() const { return used; }
};
} }
