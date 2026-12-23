// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "TgsFrame.h"

namespace physx { namespace vk {

// The scene itself never needs a host mapping. The ordinary PxScene API
// edits a CPU mirror. Send only changed 16-byte rows to the solver, then
// return the fields consumed by Sc::BodySim after integration.
class SceneBodies
{
    ComputePass exchange;
    Buffer resident,previous,packet;
    PxArray<TgsBodySim> mirror;
    enum Ownership : PxU8 { Empty, Resident, Staged };
    PxArray<PxU8> known;
    PxArray<PxU32> retired;
    // Dense report owners, active first. Keep one frame of deactivation
    // IDs so a mostly sleeping scene never needs a full report-map clear.
    PxArray<PxU32> reportOwners,reportMap;
    PxU32 priorActive=0,previousSlots=0;
    PxU32 reportCount=0,inactiveBase=0;
    PxArray<TgsBodySlot> slots;
    PxU32 capacity=0,retained=0,start=0,staged=0,rows=0;
    bool reportAccelerations=false;
    struct Params
    {
        PxU32 capacity,start,total,retired;
        PxU32 retireBase,stage,rowSize,reportCount,inactiveBase;
        PxU32 previousSlots;
        float invDt;
    };
    struct Result
    {
        TgsVector linearMass,angularClamp,sleepLinearFreeze,sleepAngularScale,rotation,position;
        float wake;
        PxU32 flags,pad[2];
    };
    VkDeviceSize resultsEnd() const;
    bool grow(Buffer&,VkDeviceSize bytes,bool host);
    void dispatch(VkCommandBuffer target,PxU32 stage,PxU32 count,float invDt=0.f);

public:
    explicit SceneBodies(Context& ctx) : exchange(ctx) {}
    ~SceneBodies();
    bool init();
    // Each prepare follows the fence for the preceding use. The slot order
    // comes from RigidPartition::gather, which verifies unique node owners.
    bool prepare(PxU32 nodes,PxU32 firstDynamic,PxU32 total,bool accelerations);
    void retire(PxU32 node);
    TgsBodySlot* active() { return slots.begin(); }
    bool stage(PxU32 slot,const TgsBodySim& body);
    bool upload(VkCommandBuffer target);
    void download(VkCommandBuffer target,float dt);
    void publish();
    const Buffer& scene() const { return resident; }
    const TgsBodySim& body(PxU32 node) const { return mirror[node]; }
    // Only after the write fence. The same fields have been patched on
    // device, so the next solver upload can skip these rows.
    TgsBodySim* writtenBody(PxU32 node) { return hasBody(node) ? &mirror[node] : nullptr; }
    bool hasBody(PxU32 node) const { return node<known.size() && known[node]!=Empty; }
    // Active reports precede the last velocity delta of deactivated nodes.
    const TgsVector* acceleration(PxU32 node,PxU32& lastNode) const;
    PxU32 nodeCapacity() const { return capacity; }
    bool activeReport(PxU32 node) const
    {
        return reportAccelerations && hasBody(node) && reportMap[node]<staged;
    }
    PxU32 reportedBodies() const { return reportCount; }
    PxU32 uploadedRows() const { return rows; }
};
} }
