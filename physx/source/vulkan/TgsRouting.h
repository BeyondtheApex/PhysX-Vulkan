// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsContacts.h"

namespace physx { namespace vk {

// Input from the incremental partitioner, before PxgContext combines slabs.
// Only partition sizes are needed on the host. No per-body scatter tables.
class TgsPartitionPlan
{
    friend class TgsRouting;
    struct Span { PxU32 firstLane, count; };
    PxArray<Span> spans;
    PxArray<PxU32> cumulative;
    PxU32 entries = 0, width = 0, staticSlabs = 1;
public:
    bool build(const PxU32* counts, PxU32 partitions, PxU32 maxPartitions);
    void staticOnly(PxU32 limit=1,PxU32 groups=1) { entries=0; width=limit; staticSlabs=groups; spans.clear(); cumulative.clear(); }
    PxU32 count() const { return entries; }
    PxU32 maxPartitions() const { return width; }
    PxU32 partitions() const { return cumulative.size(); }
    const PxU32* ends() const { return cumulative.begin(); }
    PxU32 slabs() const { return !width ? 0 : spans.empty() ? staticSlabs : (spans.size()+width-1)/width; }
    PxU32 batches() const { return cumulative.empty() ? 0 : cumulative.back(); }
    VkDeviceSize tableBytes() const { return spans.size()*sizeof(Span); }
};

class TgsRouting final : public ComputePass
{
    friend class TgsBodies;
    struct Params
    {
        PxU32 total, start, slabs, averageBase;
        PxU32 width, partitions, stage, tableBase;
        PxU32 routeBase, first, end, rowSize;
        PxU32 stride, capacity, staticCount, staticBase;
        PxU32 staticWidth, jobs, joints;
    } params = {};
    enum Stage { Scatter, Link, CloseRing, Scan, Propagate, Finalize, CountScan, CountPropagate, ScatterStatic };
    explicit TgsRouting(Context& context) : ComputePass(context) {}
    bool init();
    bool prepare(VkCommandBuffer target, const TgsPartitionPlan& plan, const AverageParams& p,
                 const ContactStream& stream, const Buffer& source, const Buffer& refs,
                 const Buffer& status, PxU32 routeBase);
    void record(VkCommandBuffer target, const TgsPartitionPlan& plan);
    void allocateRows(VkCommandBuffer target);
    void scan(VkCommandBuffer target, PxU32 count, Stage up, Stage down);
    void dispatch(VkCommandBuffer target, Stage stage, PxU32 first, PxU32 end);
};
} }
