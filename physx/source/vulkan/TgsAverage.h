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
public:
    explicit TgsAverage(Context& context) : ComputePass(context) {}
    bool init();
    // The bound buffers must stay alive until the command completes.
    bool record(const Buffer& velocities, const Buffer& refs, const Buffer& active, const AverageParams& params);
};
} }
