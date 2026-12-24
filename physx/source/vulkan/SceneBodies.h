// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "foundation/PxBitMap.h"
#include "foundation/PxHashMap.h"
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
    // CUDA's Direct GPU API updates PxgBodySim velocities. Its kinematic
    // solver inputs come from a separate CPU upload in gpuMemDmaUpBodyData.
    // Keep only explicitly written components in the Direct snapshot.
    struct KinematicVelocity
    {
        PxVec3 linear=PxVec3(0),angular=PxVec3(0);
        PxU32 mask=0;
    };
    bool reserveKinematics(PxU32 n)
    {
        // Reserve before dispatch, including space for hash load factor.
        return n==0 || kinematic.reserve(2*(kinematic.size()+n));
    }
    void writeKinematic(PxU32 node,const PxVec3* linear,const PxVec3* angular)
    {
        auto& v=kinematic[node];
        if(linear) { v.linear=*linear; v.mask|=1; }
        if(angular) { v.angular=*angular; v.mask|=2; }
    }
    const KinematicVelocity* readKinematic(PxU32 node) const
    {
        if(!kinematic.size()) return nullptr;
        const auto* found=kinematic.find(node);
        return found?&found->second:nullptr;
    }
    void eraseKinematic(PxU32 node,PxU32 mask)
    {
        if(!(kinematic[node].mask&=~mask)) kinematic.erase(node);
    }
    // CUDA single-attribute force and torque requests read the previous
    // device inverse mass and inertia until the next simulation upload.
    // Keep only the first pre-edit value per changed actor in that interval.
    struct DeviceMass { PxReal inverse; PxVec3 inertia; };
    void rememberMass(PxU32 node,PxReal inverse,const PxVec3& inertia)
    {
        if(!massValid || node>=uploadedNodes || reused.boundedTest(node) || mass.find(node)) return;
        massValid=mass.reserve(2*(mass.size()+1));
        if(massValid) mass.insert(node,{inverse,inertia});
    }
    bool hasMassSnapshot() const { return massValid; }
    const DeviceMass* priorMass(PxU32 node) const
    {
        const auto* entry=mass.size()?mass.find(node):nullptr;
        return entry?&entry->second:nullptr;
    }
    void discardMass(PxU32 node) { if(mass.size()) mass.erase(node); }
    void registerBody(PxU32 node)
    {
        // A fresh actor has no device state. Only reused node IDs need
        // a marker; initial population and appended IDs need no storage.
        if(node>=uploadedNodes) return;
        if(!reused.growAndSet(node)) massValid=false;
        else hasReused=true;
    }
    void flushMass(PxU32 nodes)
    {
        if(mass.size()) mass.clear();
        if(hasReused) reused.clear();
        hasReused=false;
        uploadedNodes=nodes;
        massValid=true;
    }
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
private:
    PxHashMap<PxU32,KinematicVelocity> kinematic{0};
    PxHashMap<PxU32,DeviceMass> mass{0};
    PxBitMap reused;
    PxU32 uploadedNodes=0;
    bool massValid=true,hasReused=false;
};
} }
