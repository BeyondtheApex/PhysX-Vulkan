// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ContactEvents.h"
#include "TgsRouting.h"
#include "TgsPrepData.h"
#include "TgsFrameData.h"
#include "PxsPartitionEdge.h"
#include "PxContact.h"

namespace physx {
namespace IG { class SimpleIslandManager; }
namespace vk {

// Indexed by PxsContactManagerBase bucket ID. Keep the outputs available
// while asleep: waking a resting contact need not generate a patch event.
struct PartitionBucket
{
    PxsContactManager* const* managers;
    PxsContactManagerOutput* outputs;
    PxU32 count;
};

// One owner of the accurate island graph's partition links. The graph
// outlives this object. Call update after the second pass, before solving.
// No edits to the graph, manager tables or links may overlap an update.
class RigidPartition
{
    PX_NOCOPY(RigidPartition)
    struct Slot
    {
        PartitionEdge edge;
        PxU32 next,patch,partition,entry,jointSlot=PX_MAX_U32;
        Slot() : edge(0),next(PX_MAX_U32),patch(0),partition(PX_MAX_U32),entry(0)
        {
            edge.mUniqueIndex=PX_MAX_U32;
        }
    };
    struct Node
    {
        PxArray<PxU32> mask,statics,staticJoints,selfContacts,selfJoints;
        PxU32 interactions=0;
    };
    struct State
    {
        PxArray<Slot> slots;
        PxArray<PxU32> indices,heads,freeIds,joints;
        PxArray<Node> nodes;
        PxArray<PxArray<PxU32> > groups,linkGroups;
        PxU32 staticCount=0,linkCount=0;
        bool copy(const State& other,PxU32 edgeCount,PxU32 nodeCount);
        bool trim(PxU32 edge,PxU32 count);
        bool add(PxU32 edge,PxU32 patch,PxNodeIndex a,PxNodeIndex b,bool special,PxU32 index,bool threshold,
                 bool joint=false,bool fixedA=false,bool fixedB=false);
    };
    State states[2];
    PxU32 front=0;
    IG::SimpleIslandManager& islands;
    const bool acceptLinks;
    IG::GPUExternalData* graph=NULL;
    PxArray<PxU32> dirty,counts;
    PxArray<PxU32> byNode,mappedNodes;
    PxBitMap marked;
    bool mark(PxU32 edge);
public:
    // Only consumers that also gather and solve the extended stream
    // may opt in. A rigid-only plan must never omit active contacts.
    explicit RigidPartition(IG::SimpleIslandManager& manager,bool linkContacts=false)
        : islands(manager),acceptLinks(linkContacts) {}
    struct LinkRange { PxU32 first,count; };
    struct LinkPlan
    {
        // Indices into the current graph, valid until its next update.
        // Dynamic partitions folded by width, then self, then static.
        PxArray<PxU32> ids,ends,jointLanes;
        PxU32 width=0,slabs=0,selfCount=0,staticCount=0;
    };
    const PartitionEdge* linkEdge(PxU32 id) const;
    PxU32 patchIndex(PxU32 id) const;
    ~RigidPartition();
    // The caller may provide extra edges when filtering/response flags change
    // without a touch transition. No publication on invalid input.
    bool update(ContactEvents& events,const PartitionBucket* buckets,PxU32 bucketCount,
                const PxU32* refreshed=NULL,PxU32 refreshCount=0,bool* unchanged=nullptr);
    // Only after update() certified no topology writes. NP indices can
    // still change outside update() on manager migration or removal.
    bool retains(const PartitionEdge* head,PxU32 uid,PxU32 npIndex) const
    {
        const auto& s=states[front];
        return uid<s.slots.size() && &s.slots[uid].edge==head && s.indices[uid]==npIndex;
    }
    bool plan(TgsPartitionPlan& result,PxU32 maxPartitions,LinkPlan* links=nullptr);
    // SDK order is static sentinel, active kinematics, active rigid bodies.
    // Slot sleep and threshold fields remain owned by the body setup pass.
    bool gather(TgsBodySlot* slots,PxU32 slotCount,PxU32 start,PxU32 bodies);
    const PxU32* solverIndices() const { return byNode.begin(); }
    PxU32 nodeCount() const { return byNode.size(); }
    PxU32 mappedCount() const { return mappedNodes.size(); }
    PxU32 staticCount() const { return states[front].staticCount; }
    PxU32 jointCount() const { return states[front].joints.size(); }
    const PartitionEdge& jointEdge(PxU32 i) const
    {
        const State& s=states[front];
        return s.slots[s.joints[i]].edge;
    }
    PxU32 size() const { return capacity()-states[front].freeIds.size(); }
    PxU32 capacity() const { return states[front].indices.size(); }
    PxU32 interactions(PxU32 node) const
    {
        return node<states[front].nodes.size() ? states[front].nodes[node].interactions : 0;
    }
    // Fill routing and work-unit metadata of one compact manifold. The
    // caller retains ownership of history, reports and point storage. Pass
    // the final SDK patch for modified contacts, NULL for GPU primitives.
    bool route(const PartitionEdge& edge,const PxU32* solverByNode,PxU32 nodeCount,
               PxU32 start,PxU32 bodies,TgsManifold& result,const PxContactPatch* patch=NULL,
               const LinkRange* links=nullptr,PxU32 width=0) const;
    // Keep actor order even when the first endpoint is the world. The
    // caller supplies the immutable row span and job index for this step.
    bool routeJoint(const PartitionEdge& edge,const PxU32* solverByNode,PxU32 nodeCount,
                    PxU32 start,PxU32 bodies,PxU32 job,PxU32 rows,TgsManifold& result,
                    const LinkRange* links=nullptr,PxU32 width=0) const;
};
} }
