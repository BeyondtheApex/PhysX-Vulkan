// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PrimitiveData.h"
#include "ComputePass.h"

namespace physx { namespace vk {
struct PrimitiveStream
{
    const Buffer& input; // PrimitivePair[], PrimitiveShape[], PrimitiveMaterial[]
    const Buffer& poses; // PrimitiveTransform[]
    const Buffer& contacts; // persistent PrimitiveContact[]
    const Buffer& status; // uint32, invalid references 1, types 2, shape/pose 4, material 8
    PxU32 pairs,shapes,materials,transforms;
    // Nonzero for device-resident rigid bodies. Append PrimitiveInstance[]
    // to input and bind a TgsBodySim[] scene as poses in that mode.
    PxU32 bodyCapacity=0;
};
class PrimitiveNphase final : public ComputePass
{
public:
    explicit PrimitiveNphase(Context& context) : ComputePass(context) {}
    bool init();
    // Operates on the caller's command buffer. One independent binding set
    // per in-flight stream. No host synchronization between the two passes.
    bool record(VkCommandBuffer target,const PrimitiveStream& s);
};
} }
