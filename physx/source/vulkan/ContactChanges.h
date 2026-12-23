// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "ContactChangeData.h"

namespace physx { namespace vk {
struct PrimitiveStream;
struct MeshStream;
class ContactChanges final : public ComputePass
{
    friend class PrimitiveNphase;
    friend class MeshMidphase;
    friend class SceneSDFPairs;
    struct Params
    {
        PxU32 pairs,stage,count,rowSize;
        PxU32 level,parent,emitReports,reserved;
    } params = {};
    explicit ContactChanges(Context& context) : ComputePass(context) {}
    bool init();
    void record(VkCommandBuffer target,const PrimitiveStream& input);
    void record(VkCommandBuffer target,const MeshStream& input);
    void recordSdf(VkCommandBuffer target,const Buffer& reports,Buffer& changes,PxU32 managers);
    void scan(VkCommandBuffer target);
    void dispatch(VkCommandBuffer target,PxU32 stage,PxU32 count,PxU32 level,PxU32 parent);
public:
    // Header, up to 2*pairs changes, pairs active entries, pairs locations,
    // 16-byte padding, then a uint4 per workgroup at each level of the scan.
    static VkDeviceSize activeOffset(PxU32 pairs)
    {
        return sizeof(ContactChangeHeader)+VkDeviceSize(pairs)*2*sizeof(ContactChange);
    }
    static VkDeviceSize locationOffset(PxU32 pairs)
    {
        return activeOffset(pairs)+VkDeviceSize(pairs)*sizeof(ActiveContact);
    }
    static VkDeviceSize dataBytes(PxU32 pairs)
    {
        return (locationOffset(pairs)+VkDeviceSize(pairs)*sizeof(ContactLocation)+15)&~VkDeviceSize(15);
    }
    static VkDeviceSize bytes(PxU32 pairs)
    {
        VkDeviceSize result=dataBytes(pairs);
        for(VkDeviceSize n=pairs;n>128;)
        {
            n=(n+127)/128;
            result+=16*n;
        }
        return result;
    }
    // Optional unmodified PxContactPatch[pairs] and PxContact[pairs*pointLimit].
    static VkDeviceSize reportBytes(PxU32 pairs,PxU32 pointLimit=2) { return VkDeviceSize(pairs)*(64+16*pointLimit); }
};
} }
