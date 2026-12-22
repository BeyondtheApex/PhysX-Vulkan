// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsAverage.h"
#include "TgsContactData.h"

namespace physx { namespace vk {
struct ContactStream
{
    const Buffer& data;
    PxU32 rows;
    PxU32 partitions;
    const PxU32* ends; // cumulative batch counts, immutable while recording
};

class TgsContacts final : public ComputePass
{
    // Owner checks storage sizes, clears the status buffer and claims the
    // initial velocities before validation of the partition chain.
    friend class TgsBodies;
    struct Params
    {
        PxU32 start, total, stride, slabs;
        PxU32 batchCount, rows, first, end;
        PxU32 stage, rowSize;
        float elapsed, minPen;
    } params = {};
    PxU32 partitions = 0;
    const PxU32* ends = NULL;
    enum Stage { Claim, Check, Mark, Solve };
    void dispatch(VkCommandBuffer target, Stage stage, PxU32 first, PxU32 end);
    explicit TgsContacts(Context& context) : ComputePass(context) {}
    bool init();
    bool prepare(const AverageParams& p, const ContactStream& stream, const Buffer& velocities,
                 const Buffer& active, const Buffer& status);
    void validate(VkCommandBuffer target);
    void mark(VkCommandBuffer target, float elapsed, float minPen);
    void solve(VkCommandBuffer target);
};
} }
