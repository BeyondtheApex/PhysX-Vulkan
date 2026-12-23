// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsRouting.h"
#include "TgsPrepData.h"

namespace physx { namespace vk {
// A caller with a compact partition plan can reserve a contiguous range
// for an unmodified primitive contact bucket. The manager ID is stored in
// TgsManifold::manager. The point slots per entry must be exclusive.
struct PrimitiveRange
{
    const Buffer& contacts;
    const Buffer& status;
    PxU32 managers,first,count,firstPoint;
    // Set this to use the full change packet as status. Force offsets are
    // then taken from the device's compact point stream plus forceBase.
    bool compactForces=false;
    PxU32 forceBase=0,pointLimit=2;
    // With meshes, contacts holds the compact primitive SDK reports then
    // MeshReport<24 or 28>[meshPairs]. Each mesh owns four consecutive solver IDs.
    // On entry, count and firstPoint give the manager patch and point counts.
    PxU32 meshPairs=0;
    bool paddedMeshes=false;
};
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
    // With a plan, supply count()+staticCount unordered, unpadded manifolds with
    // partition and entry instead of slab and outA. outB and firstRow are
    // ignored. For static or kinematic B, use partition=UINT32_MAX and
    // entry=the zero-based ordinal for A in SDK solve order, counted
    // independently for static joints and static contacts.
    // The GPU packs actual rows within ContactStream::rows.
    // The references buffer is then GPU scratch/output, never an input.
    const TgsPartitionPlan* plan = NULL;
    const PrimitiveRange* primitives = NULL;
    float ccdMaxSeparation=PX_MAX_F32;
};

class TgsPrep final : public ComputePass
{
    friend class TgsBodies;
    ComputePass primitive;
    struct PrimitiveParams
    {
        PxU32 first,count,pointStart,pairs,bodies,entries,frameStatus,rowSize,stage;
        PxU32 compactForces,forceBase,forceCount,pointLimit,meshPairs,reportStride;
    } input = {};
    struct Params
    {
        PxU32 bodies, patches, points, indices;
        PxU32 previousBase, previousCount, currentBase, stage;
        float step, invStep, dt, invDt;
        float bounce, offset, correlation, bias;
        PxU32 rowSize;
        PxU32 forceCount, reportCount, reportBase, claimBase;
        PxU32 entries, routeBase, width, pgs;
        float ccdMaxSeparation;
    } params = {};
    enum Stage { Headers, Rows, Reports };
    explicit TgsPrep(Context& context) : ComputePass(context),primitive(context) {}
    bool init();
    bool prepare(const PrepStream& prep, const ContactStream& stream, const AverageParams& p,
                 const Buffer& status, PxU32 claimBase, PxU32 routeBase, float step, float invDt);
    void dispatch(VkCommandBuffer cmdBuffer, Stage stage);
    void gatherPrimitives(VkCommandBuffer target);
};
} }
