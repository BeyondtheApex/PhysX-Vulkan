// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"

namespace physx { namespace vk {
struct AverageParams
{
    PxU32 bodies, start, articulations, slabs, averageBase, outputBase, lanes;
};

class TgsAverage final : public ComputePass
{
    struct Push
    {
        AverageParams p;
        PxU32 rowSize, checkStatus;
    } constants = {};
public:
    explicit TgsAverage(Context& context) : ComputePass(context) {}
    bool init();
    // Prepare once per submission. Do not change bindings while commands are in flight.
    bool prepare(const Buffer& velocities, const Buffer& refs, const Buffer& active, const AverageParams& p,
                 const Buffer* status = NULL);
    void record(VkCommandBuffer target);
};
} }
