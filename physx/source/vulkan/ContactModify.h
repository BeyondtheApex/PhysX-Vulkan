// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "PxContactModifyCallback.h"

namespace physx {
class PxsContext;
namespace vk {
struct PartitionBucket;
class SDFContacts;

class ContactModify final : public ComputePass
{
    struct Job
    {
        PxU32 patch,point,face,base;
        PxU32 patches,count,flags,result;
    };
    static_assert(sizeof(Job)==32,"contact modification job ABI");
    Buffer packet;
    PxArray<PxContactModifyPair> pairs;
    PxArray<VkBufferCopy> toSolver,fromSolver;
    bool dispatch(PxU32 stage);
public:
    struct Range { PxU32 firstPatch,firstPoint; };
    PxArray<Range> ranges;
    PxArray<PxU32> owners,zeroThresholds;
    PxU32 points=0;
    explicit ContactModify(Context& ctx) : ComputePass(ctx) {}
    const Buffer& reports() const { return packet; }
    ~ContactModify() { packet.destroy(device); }
    bool run(PxsContext& ll,const PartitionBucket& bucket,const Buffer& reports,PxU32 candidates,
             const SDFContacts* sdf,PxU64 pointBase);
    void gather(VkCommandBuffer target,const Buffer& source,VkDeviceSize pointOffset);
    void scatter(VkCommandBuffer target,const Buffer& cache,VkDeviceSize forceOffset);
};
} }
