// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsAverage.h"
#include "TgsBodyData.h"

namespace physx { namespace vk {
class TgsBodies final : public ComputePass
{
    TgsAverage average;
    struct Params
    {
        PxU32 total, start, slabs, outputBase;
        PxU32 averageBase, op, rowSize;
        float invDt;
        TgsVector gravityDt;
    } params = {};
    enum Stage { Validate, Initialize, Accelerate, Integrate, Scatter, WriteBack };
    void dispatch(Stage stage);
public:
    explicit TgsBodies(Context& context) : ComputePass(context), average(context) {}
    bool init();
    // Record into cmd after begin() and uploads. Bindings and references are
    // immutable for this submission. status[0] must be zero before committing
    // results (bit 0 invalid offset, bit 1 conflicting scatter destinations).
    static VkDeviceSize statusBytes(const AverageParams& p) { return (1+p.averageBase/96)*sizeof(PxU32); }
    bool initialize(const AverageParams& p, const Buffer& velocities, const Buffer& refs, const Buffer& active,
                    const Buffer& bodies, const Buffer& status, TgsVector gravityStepDt, float invDt);
    void accelerate() { dispatch(Accelerate); }
    void reduce();
    void propagate(bool velocityIteration);
    void writeBack() { dispatch(WriteBack); }
};
} }
