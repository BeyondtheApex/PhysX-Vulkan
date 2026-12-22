// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PrimitiveData.h"
#include "ContactChanges.h"

namespace physx { namespace vk {
struct PrimitiveStream
{
    const Buffer& input; // PrimitivePair[], PrimitiveShape[], PrimitiveMaterial[]
    const Buffer& poses; // PrimitiveTransform[]
    const Buffer& contacts; // persistent PrimitiveContact[]
    const Buffer& status; // invalid references 1, types 2, shape/pose 4, material 8, remap 16
    PxU32 pairs,shapes,materials,transforms;
    // Nonzero for device-resident rigid bodies. Append PrimitiveInstance[]
    // to input and bind a TgsBodySim[] scene as poses in that mode.
    PxU32 bodyCapacity=0;
    // Optional compact events/active list and unmodified SDK contact stream.
    // Reports require changes. See ContactChanges for buffer sizing.
    const Buffer* changes=NULL;
    const Buffer* reports=NULL;
    // Optional in-place migration. Append PrimitiveRemap[pairs] to input.
    // Keep old contact storage intact up to previousPairs until execution.
    bool remap=false;
    PxU32 previousPairs=0;
    // Six enables box pairs and reserves an additional float4[4] per pair.
    PxU32 pointLimit=2;
    VkDeviceSize statusBytes() const
    {
        return 4+(remap && pairs ? 4*(VkDeviceSize(pairs)+(VkDeviceSize(previousPairs)+31)/32) : 0);
    }
};
class PrimitiveNphase final : public ComputePass
{
    ContactChanges changes;
    ComputePass boxes;
public:
    explicit PrimitiveNphase(Context& context) : ComputePass(context),changes(context),boxes(context) {}
    bool init();
    // Operates on the caller's command buffer. One independent binding set
    // per in-flight stream. No host synchronization between passes.
    bool record(VkCommandBuffer target,const PrimitiveStream& s);
};
} }
