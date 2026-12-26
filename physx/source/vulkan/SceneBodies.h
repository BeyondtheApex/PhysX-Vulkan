// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "PxNodeIndex.h"
#include "foundation/PxBitMap.h"
#include "foundation/PxQuat.h"
#include "DirectMass.h"
#include "TgsFrame.h"
#include <cstring>

namespace physx { namespace vk {

// The scene itself never needs a host mapping. The ordinary PxScene API
// edits a CPU mirror. Send only changed 16-byte rows to the solver, then
// return the fields consumed by Sc::BodySim after integration.
class SceneBodies
{
    ComputePass exchange;
    Buffer resident,previous,packet,spare;
    Buffer scratch; // Device-local exchange rows. Seeds transfer straight to resident.
    PxArray<PxU8> checkpoint;
    PxU32 checkpointCapacity=0;
    bool transactional=false;
    // Only in Direct mode. Both copies of a published header survive
    // until the next prepare, since there is no result download.
    PxU32 publishedHeaders=0;
    bool compareHeaders=false;
    PxArray<TgsBodySim> mirror;
    // Low bits track ownership and failed attribute uploads. In the
    // kinematic state the first queued write initializes a component
    // mask in externalLinear.w. Only the device knows its selection.
    enum Ownership : PxU8 { Empty, Resident, Kinematic, Staged=4, Refresh=8, MaskReady=16 };
    PxArray<PxU8> known;
    PxArray<PxU32> retired;
    PxArray<VkBufferCopy> seeds;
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
    bool pendingMotion=false;
public:
    struct Result
    {
        TgsVector linearMass,angularClamp,sleepLinearFreeze,sleepAngularScale,rotation,position;
        float wake;
        PxU32 flags,pad[2];
    };
private:
    VkDeviceSize resultsEnd() const;
    void finishPublish();
    bool grow(Buffer&,VkDeviceSize bytes,bool host);
    void dispatch(VkCommandBuffer target,PxU32 stage,PxU32 count,float invDt=0.f);

public:
    // CUDA's Direct GPU API updates PxgBodySim velocities. Its kinematic
    // solver inputs come from a separate CPU upload in gpuMemDmaUpBodyData.
    // Keep only explicitly written components in the Direct snapshot.
    struct KinematicVelocity
    {
        PxVec3 linear=PxVec3(0),angular=PxVec3(0);
        PxU32 mask=0,targetMask=0;
    };
    // The CPU acceleration getter measures the first kinematic sample
    // from the last SDK setter. Direct reads instead start at the last
    // device velocity. Keep only switching actors, for one successful step.
    struct Transition { PxVec3 linear,angular; float inverseDt=0; };
    using Transitions=PxHashMap<PxU32,Transition>;
    Transitions& pendingTransitions() { return transitions[pending]; }
    void publishTransitions()
    {
        pending^=1;
        if(transitions[pending].size()) transitions[pending].clear();
    }
    void forgetTransition(PxU32 node)
    {
        for(auto& table:transitions) if(table.size()) table.erase(node);
    }
    const Transition* directTransition(PxU32 node) const
    {
        const auto& table=transitions[pending^1];
        const auto* entry=table.size()?table.find(node):nullptr;
        return entry?&entry->second:nullptr;
    }
    bool reserveKinematics(PxU32 n)
    {
        // Reserve before dispatch, including space for hash load factor.
        return n==0 || kinematic.reserve(2*(kinematic.size()+n));
    }
    void writeKinematic(PxU32 node,const PxVec3* linear,const PxVec3* angular)
    {
        auto& v=kinematic[node];
        if(linear) { v.linear=*linear; v.mask|=1; v.targetMask&=~1u; }
        if(angular) { v.angular=*angular; v.mask|=2; v.targetMask&=~2u; }
    }
    const KinematicVelocity* readKinematic(PxU32 node) const
    {
        if(!kinematic.size()) return nullptr;
        const auto* found=kinematic.find(node);
        return found?&found->second:nullptr;
    }
    void eraseKinematic(PxU32 node,PxU32 mask)
    {
        auto& v=kinematic[node];
        v.targetMask&=~mask;
        if(!(v.mask&=~mask)) kinematic.erase(node);
    }
    // A queued SDK target is not a completed device update. Supersede
    // only the edits that predate it, and only once the step succeeds.
    void queueTarget(PxU32 node)
    {
        if(!readKinematic(node)) return;
        auto& v=kinematic[node];
        v.targetMask=v.mask;
        hasTargets=true;
    }
    void flushTargets(const PxNodeIndex* activeNodes,PxU32 count)
    {
        if(!hasTargets) return;
        for(PxU32 i=0;i<count;i++)
        {
            const PxU32 node=activeNodes[i].index();
            const auto* v=readKinematic(node);
            if(v && v->targetMask) eraseKinematic(node,v->targetMask);
        }
        hasTargets=false;
    }
    void rememberMass(PxU32 node,PxReal inverse,const PxVec3& inertia)
    {
        if(node<uploadedNodes && !reused.boundedTest(node)) mass.remember(node,inverse,inertia);
    }
    bool hasMassSnapshot() const { return mass.valid(); }
    const DeviceMass* priorMass(PxU32 node) const { return mass.find(node); }
    // Only rotations are snapshotted. Translations always follow the live
    // actor, including an origin shift between two local COM edits.
    struct MassFrame { PxQuat local,world,actor; };
    void rememberFrame(PxU32 node,const PxQuat& local,const PxQuat& world,PxQuat& actor)
    {
        if(node>=uploadedNodes || reused.boundedTest(node)) return;
        // Repeated COM edits collapse to a single device upload. Reuse
        // the actor rotation to avoid rounding through intermediate frames.
        if(const auto* saved=priorFrame(node)) { actor=saved->actor; return; }
        if(frame.reserve(2*(frame.size()+1))) frame.insert(node,{local,world,actor});
        else mass.invalidate();
    }
    const MassFrame* priorFrame(PxU32 node) const
    {
        const auto* old=frame.find(node);
        return old?&old->second:nullptr;
    }
    void publishFrame(PxU32 node,const PxQuat& actor,const PxQuat& world)
    {
        PX_ASSERT(priorFrame(node));
        auto& saved=frame[node];
        saved.world=world;
        saved.actor=actor;
    }
    void discardMass(PxU32 node)
    {
        mass.discard(node);
        if(frame.size()) frame.erase(node);
    }
    using NewBodies=PxHashMap<PxU32,bool>;
    NewBodies::Iterator newBodies() { return inserted.getIterator(); }
    bool needsSeeds() const { return inserted.size()!=0; }
    bool seed(PxU32 node,const TgsBodySim& body);
    bool needsReset(PxU32 node) const { return hasBody(node) && (known[node]&Kinematic); }
    bool hasWriteMask(PxU32 node) const { return hasBody(node) && (known[node]&MaskReady); }
    void beginWriteMask(PxU32 node) { known[node]|=MaskReady; }
    bool registerBody(PxU32 node)
    {
        if(deviceMotion() && !inserted.insert(node,true)) return false;
        // A fresh actor has no device state. Only reused node IDs need
        // a marker; initial population and appended IDs need no storage.
        if(node>=uploadedNodes) return true;
        if(!reused.growAndSet(node)) mass.invalidate();
        else hasReused=true;
        return true;
    }
    void flushMass(PxU32 nodes)
    {
        mass.flush();
        if(frame.size()) frame.clear();
        if(hasReused) reused.clear();
        hasReused=false;
        uploadedNodes=nodes;
    }
    enum class Motion { Mirror, Device };
    explicit SceneBodies(Context& ctx,Motion mode=Motion::Mirror) : exchange(ctx),motion(mode) {}
    bool deviceMotion() const { return motion==Motion::Device; }
    ~SceneBodies();
    bool init();
    // Each prepare follows the fence for the preceding use. The slot order
    // comes from RigidPartition::gather, which verifies unique node owners.
    // A provisional header may only be consumed after validating the
    // complete slot order, ownership and both live island counters.
    bool prepare(PxU32 nodes,PxU32 firstDynamic,PxU32 total,bool accelerations,bool recoverable=false,
                 bool* provisional=nullptr);
    void reject();
    void retire(PxU32 node);
    void resetVelocity(PxU32 node)
    {
        if(deviceMotion() && hasBody(node)) known[node]=Kinematic;
    }
    TgsBodySlot* active() { return slots.begin(); }
    bool stage(PxU32 slot,const TgsBodySim& body);
    // Tasks sample the live SDK records, never a previous-frame actor list.
    // Writes must have completed before sampling. A recycled or reset node
    // always takes stage(), as do edits of any bit in the packed record.
    bool canSample() const { return !kinematic.size() && !needsSeeds() && capacity; }
    bool unchanged(PxU32 node,const TgsBodySim& current) const
    {
        return node<known.size() && known[node]==Resident && !std::memcmp(&mirror[node],&current,sizeof(current));
    }
    bool canStageUnchanged(PxU32 node) const { return node<capacity && known[node]==Resident; }
    bool stageUnchanged(PxU32 slot)
    {
        if(slot!=start+staged || slot>=slots.size()) return false;
        auto& header=slots[slot];
        if(!canStageUnchanged(header.node)) return false;
        header.reserved=2*slots.size()+rows;
        header.bodyFlags=0;
        known[header.node]=Staged;
        ++staged;
        return true;
    }
    bool upload(VkCommandBuffer target,bool retainedSlots=false);
    void download(VkCommandBuffer target,float dt);
private:
    TgsBodySim& updateMotion(PxU32 i,PxU32 node)
    {
        auto& body=mirror[node];
        const auto& result=static_cast<const Result*>(packet.mapped)[i-start];
        body.linearMass=result.linearMass;
        body.angularClamp=result.angularClamp;
        body.sleepLinearFreeze=result.sleepLinearFreeze;
        body.sleepAngularScale=result.sleepAngularScale;
        body.rotation=result.rotation;
        body.position=result.position;
        body.thresholds.y=result.wake;
        body.flags=result.flags;
        constexpr PxU32 retainAccelerations=1u<<8;
        if(!(result.flags&retainAccelerations)) body.externalLinear=body.externalAngular={};
        return body;
    }

public:
    // The completed download packet is already a complete copy of the
    // changing motion fields. Keep it until a consumer needs the expanded
    // CPU shadow or another validated solve replaces the very same rows.
    void restoreMotion()
    {
        if(!pendingMotion) return;
        PX_ASSERT(!deviceMotion() && start==1);
        for(PxU32 i=start;i<slots.size();++i)
        {
            const PxU32 node=slots[i].node;
            if(known[node]!=Resident) continue; // retired before reuse
            updateMotion(i,node).flags&=~30u;
        }
        pendingMotion=false;
    }
    // Reordered, invalidated or retired slots require expansion.
    template<class Matches> void replaceMotion(PxU32 count,Matches matches)
    {
        if(!pendingMotion || count!=slots.size()-1) return;
        for(PxU32 i=0;i<count;++i)
        {
            const PxU32 node=slots[i+1].node;
            if(!matches(i,node) || !canStageUnchanged(node)) return;
        }
        pendingMotion=false;
    }
    template<class Commit> void publishMotion(PxU32 first,PxU32 end,Commit commit)
    {
        PX_ASSERT(!deviceMotion() && !kinematic.size() && start==1 && first>=1 && end<=slots.size());
        const auto* results=static_cast<const Result*>(packet.mapped);
        for(PxU32 i=first;i<end;++i)
        {
            const PxU32 node=slots[i].node;
            known[node]=Resident;
            commit(i,node,results[i-1]);
        }
    }
    // Publish each ordinary SDK body while its mirror rows are hot.
    // Called only after the entire submission has passed validation.
    template<bool serial,class Commit> void publishRange(PxU32 first,PxU32 end,Commit commit)
    {
        PX_ASSERT(first>=start && end<=slots.size() && (serial || !kinematic.size()));
        for(PxU32 i=first;i<end;++i)
        {
            const PxU32 node=slots[i].node;
            retireKinematic(serial,node);
            if(deviceMotion())
            {
                known[node]=Resident;
                continue;
            }
            auto& body=updateMotion(i,node);
            known[node]=Resident;
            commit(i,node,body);
            // The SDK receives the frame flags above and consumes them in
            // ScAfterIntegrationTask. Match the retained device row, where
            // these one-frame events ended at download. A later SDK edit
            // still compares the entire row and can set any of them again.
            body.flags&=~30u;
        }
    }
    void finishRanges(bool compact=false) { finishPublish(); pendingMotion=compact; }
    template<class Commit> void publish(Commit commit)
    {
        publishRange<true>(start,slots.size(),commit);
        finishPublish();
    }
    void publish() { publish([](PxU32,PxU32,const TgsBodySim&){}); }
    const Buffer& scene() const { return resident; }
    // In device mode the CPU copy contains only the last SDK upload.
    const TgsBodySim& body(PxU32 node) const { PX_ASSERT(!deviceMotion()); return mirror[node]; }
    // Only after the write fence. The same fields have been patched on
    // device, so the next solver upload can skip these rows.
    TgsBodySim* writtenBody(PxU32 node) { return hasBody(node) ? &mirror[node] : nullptr; }
    bool hasBody(PxU32 node) const { return node<known.size() && known[node]!=Empty; }
    // Only rigid BodySim instances own these slots. Retire clears the old
    // owner before its ID can be recycled. Check live ownership bytes, not
    // an actor count or a cached pointer that could survive scene edits.
    bool denseResident(PxU32 nodes) const
    {
        if(!deviceMotion() || !nodes || nodes!=capacity || nodes!=known.size() || needsSeeds()) return false;
        // Unaligned byte storage. Copy into a local integer rather than
        // aliasing it as a wider array. Check the tail without overread.
        constexpr PxU64 residentBytes=0x0101010101010101ull*PxU64(Resident);
        PxU32 i=0;
        for(;nodes-i>=8;i+=8)
        {
            PxU64 word;
            PxMemCopy(&word,known.begin()+i,sizeof(word));
            if(word!=residentBytes) return false;
        }
        for(;i<nodes;++i)
            if(known[i]!=Resident) return false;
        return true;
    }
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
    void retireKinematic(bool serial,PxU32 node)
    {
        if(serial && kinematic.size()) kinematic.erase(node);
    }
    const Motion motion;
    NewBodies inserted{0};
    PxHashMap<PxU32,KinematicVelocity> kinematic{0};
    Transitions transitions[2]={{0},{0}};
    PxU32 pending=0;
    DirectMass<PxU32> mass;
    PxHashMap<PxU32,MassFrame> frame{0};
    PxBitMap reused;
    PxU32 uploadedNodes=0;
    bool hasReused=false,hasTargets=false;
};
} }
