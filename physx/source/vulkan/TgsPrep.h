// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsContacts.h"
#include "TgsPrepData.h"

namespace physx { namespace vk {
struct PrepStream
{
    // Contiguous arrays of bodies, manifolds (32 per batch), points, then
    // uint32 indices relative to the previous cache span, padded to 16 bytes.
    const Buffer& source;
    const Buffer& cache;
    PxU32 points, indices, previousBase, previousCount, currentBase;
    // After both cache spans, forceCount FP32 impulses followed by
    // reportCount records matching PxgFrictionPatchGPU (13 words each).
    PxU32 forceCount, reportCount;
    float dt, invStep, bounceThreshold, frictionOffset, correlationDistance, bias;
};

class TgsPrep final : public ComputePass
{
    friend class TgsBodies;
    struct Params
    {
        PxU32 bodies, patches, points, indices;
        PxU32 previousBase, previousCount, currentBase, stage;
        float step, invStep, dt, invDt;
        float bounce, offset, correlation, bias;
        PxU32 rowSize;
        PxU32 forceCount, reportCount, reportBase, claimBase;
    } params = {};
    enum Stage { Headers, Rows, Reports };
    explicit TgsPrep(Context& context) : ComputePass(context) {}
    bool init();
    bool prepare(const PrepStream& prep, const ContactStream& stream, const AverageParams& p,
                 const Buffer& status, PxU32 claimBase, float step, float invDt);
    void dispatch(VkCommandBuffer cmdBuffer, Stage stage);
};
} }
