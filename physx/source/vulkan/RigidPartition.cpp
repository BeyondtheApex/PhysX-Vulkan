// SPDX-License-Identifier: Apache-2.0
#include "RigidPartition.h"
#include "DyConstraint.h"
#include "TgsJointData.h"
#include "PxsContactManager.h"
#include "PxsVulkanContactCount.h"
#include "PxsSimpleIslandManager.h"
#include "PxsNphaseCommon.h"
#include "PxMaterial.h"

namespace physx { namespace vk {
namespace {
const PxU32 none=PX_MAX_U32;
template<class T> bool copyList(PxArray<T>& dst,const PxArray<T>& src)
{
    if(!dst.resize(src.size())) return false;
    for(PxU32 i=0;i<src.size();++i) dst[i]=src[i];
    return true;
}
template<class T> bool room(PxArray<T>& items)
{
    return items.size()<items.capacity() ||
           (items.size()<0x40000000u && items.reserve(PxMax(4u,items.size()*2)));
}
PxsContactManagerOutput* lookup(const PartitionBucket* buckets,PxU32 count,PxsContactManager& manager)
{
    typedef PxsContactManagerBase Id;
    const PxU32 id=manager.getWorkUnit().mNpIndex;
    const PxU32 bucket=Id::computeBucketIndexFromId(id),slot=Id::computeIndexFromId(id);
    if((id&Id::NEW_CONTACT_MANAGER_MASK) || bucket>=count) return NULL;
    const PartitionBucket& b=buckets[bucket];
    if(!b.outputs || !b.managers || slot>=b.count || b.managers[slot]!=&manager) return NULL;
    return b.outputs+slot;
}
}

bool RigidPartition::State::copy(const State& other,PxU32 edges,PxU32 nodeCount)
{
    // Stage a topology change without relocating any published PartitionEdge.
    if(!copyList(slots,other.slots) || !copyList(indices,other.indices) || !copyList(joints,other.joints) ||
       !copyList(heads,other.heads) || !heads.resize(PxMax(edges,heads.size()),none) ||
       !copyList(freeIds,other.freeIds) || !freeIds.reserve(slots.size()) ||
       !nodes.resize(PxMax(nodeCount,other.nodes.size())) || !groups.resize(other.groups.size()) ||
       !linkGroups.resize(other.linkGroups.size())) return false;
    for(PxU32 i=0;i<groups.size();++i)
        if(!copyList(groups[i],other.groups[i])) return false;
    for(PxU32 i=0;i<linkGroups.size();++i)
        if(!copyList(linkGroups[i],other.linkGroups[i])) return false;
    for(PxU32 i=0;i<nodes.size();++i)
    {
        Node& n=nodes[i];
        if(i<other.nodes.size())
        {
            const Node& old=other.nodes[i];
            if(!copyList(n.mask,old.mask) || !copyList(n.statics,old.statics) ||
               !copyList(n.staticJoints,old.staticJoints) || !copyList(n.selfContacts,old.selfContacts) ||
               !copyList(n.selfJoints,old.selfJoints)) return false;
            n.interactions=old.interactions;
        }
        else { n.mask.clear(); n.statics.clear(); n.staticJoints.clear(); n.selfContacts.clear(); n.selfJoints.clear(); n.interactions=0; }
    }
    staticCount=other.staticCount;
    linkCount=other.linkCount;
    return true;
}

bool RigidPartition::State::trim(PxU32 edge,PxU32 count)
{
    // Lists are last patch first. Preserve the SDK swap-with-last ordinal
    // when removing from a dynamic partition or a body's static contacts.
    while(heads[edge]!=none)
    {
        const PxU32 id=heads[edge];
        const Slot& s=slots[id];
        if(s.patch<count) break;
        const PxNodeIndex a=s.edge.mNode0,b=s.edge.mNode1;
        if(!s.patch)
        {
            if(a.isValid()) --nodes[a.index()].interactions;
            if(b.isValid()) --nodes[b.index()].interactions;
        }
        const bool link=a.isArticulation() || b.isArticulation();
        if(link) --linkCount;
        const PxU32 owner=a.isArticulation() || !link?a.index():b.index();
        PxArray<PxU32>& group=s.partition!=none ? (link?linkGroups:groups)[s.partition] :
            !s.edge.isContact() ? (a.index()==b.index()?nodes[owner].selfJoints:nodes[owner].staticJoints) :
            a.index()==b.index() ? nodes[owner].selfContacts : nodes[owner].statics;
        if(s.entry>=group.size() || group[s.entry]!=id) return false;
        if(link && s.partition==none)
        {
            // SDK articulation lists preserve order even on removal.
            group.remove(s.entry);
            for(PxU32 i=s.entry;i<group.size();++i) slots[group[i]].entry=i;
        }
        else
        {
            slots[group.back()].entry=s.entry;
            group.replaceWithLast(s.entry);
        }
        if(s.partition==none) { if(!link) --staticCount; }
        else
        {
            const PxU32 mask=~(1u<<(s.partition%32));
            if(!s.edge.hasInfiniteMass0()) nodes[a.index()].mask[s.partition/32]&=mask;
            if(!s.edge.hasInfiniteMass1()) nodes[b.index()].mask[s.partition/32]&=mask;
        }
        if(!link && !s.edge.isContact())
        {
            if(s.jointSlot>=joints.size() || joints[s.jointSlot]!=id) return false;
            slots[joints.back()].jointSlot=s.jointSlot;
            joints.replaceWithLast(s.jointSlot);
        }
        heads[edge]=s.next;
        indices[id]=none;
        freeIds.pushBack(id);
    }
    return true;
}

bool RigidPartition::State::add(PxU32 edge,PxU32 patch,PxNodeIndex a,PxNodeIndex b,bool special,
                                PxU32 np,bool threshold,bool joint,bool fixedA,bool fixedB)
{
    PxU32 id;
    if(freeIds.empty())
    {
        if(!room(slots) || !room(indices)) return false;
        id=slots.size();
        slots.pushBack(Slot());
        indices.pushBack(np);
    }
    else
    {
        id=freeIds.popBack();
        indices[id]=np;
    }
    Slot& s=slots[id];
    s=Slot();
    // The SDK constructor deliberately leaves mUniqueIndex untouched.
    PX_PLACEMENT_NEW(&s.edge,PartitionEdge)(edge);
    s.edge.mUniqueIndex=id;
    s.edge.mNode0=a;
    s.edge.mNode1=b;
    if(!joint) s.edge.setIsContact();
    else if(!a.isArticulation() && !b.isArticulation())
    {
        if(!room(joints)) return false;
        s.jointSlot=joints.size();
        joints.pushBack(id);
    }
    if(fixedA) s.edge.setInfiniteMass0();
    if(special || fixedB) s.edge.setInfiniteMass1();
    if(threshold) s.edge.setHasThreshold();
    s.patch=patch;
    s.next=heads[edge];
    heads[edge]=id;
    if(!patch)
    {
        if(a.isValid()) ++nodes[a.index()].interactions;
        if(b.isValid()) ++nodes[b.index()].interactions;
    }
    const bool link=a.isArticulation() || b.isArticulation();
    if(link)
    {
        ++linkCount;
        const bool self=a.index()==b.index();
        if(self || fixedA || fixedB)
        {
            const PxNodeIndex owner=a.isArticulation()?a:b;
            Node& node=nodes[owner.index()];
            PxArray<PxU32>& list=joint ? (self?node.selfJoints:node.staticJoints) : (self?node.selfContacts:node.statics);
            // PxgBodySimManager limits the dedicated lists per tree.
            // Excess contacts continue through ordinary graph coloring.
            if(list.size()<(self?32u:16u))
            {
                if(!room(list)) return false;
                s.edge.setSpecialHandled();
                s.entry=list.size();
                list.pushBack(id);
                if(!self || joint)
                {
                    // Insert before equal link ids, matching the SDK.
                    while(s.entry)
                    {
                        Slot& prev=slots[list[s.entry-1]];
                        const PxNodeIndex other=prev.edge.isArticulation0()?prev.edge.mNode0:prev.edge.mNode1;
                        if(other.articulationLinkId()<owner.articulationLinkId()) break;
                        prev.entry=s.entry;
                        list[s.entry--]=prev.edge.mUniqueIndex;
                    }
                    list[s.entry]=id;
                }
                return true;
            }
        }
    }
    if(special)
    {
        PxArray<PxU32>& list=joint ? nodes[a.index()].staticJoints : nodes[a.index()].statics;
        if(!room(list)) return false;
        s.edge.setSpecialHandled();
        s.entry=list.size();
        list.pushBack(id);
        ++staticCount;
        return true;
    }
    // Same first free bit per 32 true partitions as addEdge_Stage2.
    // gpuMaxNumPartitions is applied later when combining solver slabs.
    Node* first=fixedA ? NULL : &nodes[a.index()];
    Node* second=fixedB ? NULL : &nodes[b.index()];
    for(PxU32 slab=0;slab<65536/32;++slab)
    {
        if((first && slab>=first->mask.size() && !first->mask.resize(slab+1)) ||
           (second && slab>=second->mask.size() && !second->mask.resize(slab+1))) return false;
        const PxU32 available=~((first ? first->mask[slab] : 0u)|(second ? second->mask[slab] : 0u));
        if(!available) continue;
        const PxU32 bit=PxLowestSetBit(available);
        if(first) first->mask[slab]|=1u<<bit;
        if(second) second->mask[slab]|=1u<<bit;
        s.partition=slab*32+bit;
        auto& partitions=link?linkGroups:groups;
        if(s.partition>=partitions.size() && !partitions.resize(s.partition+1)) return false;
        PxArray<PxU32>& group=partitions[s.partition];
        if(!room(group)) return false;
        s.entry=group.size();
        group.pushBack(id);
        return true;
    }
    return false;
}

bool RigidPartition::mark(PxU32 edge)
{
    if(edge>=islands.getNbEdgeHandles()) return false;
    if(!marked.test(edge))
    {
        if(!room(dirty)) return false;
        dirty.pushBack(edge);
        marked.set(edge);
    }
    return true;
}

RigidPartition::~RigidPartition()
{
    if(!graph) return;
    State& old=states[front];
    for(PxU32 i=0;i<old.heads.size();++i)
        if(old.heads[i]!=none && graph->getFirstPartitionEdge(i)==&old.slots[old.heads[i]].edge)
            graph->setFirstPartitionEdge(i,NULL);
    // Only this owner publishes links to this graph.
    graph->clearDestroyedPartitionEdges();
    graph->setEdgeNodeIndexPtr(NULL);
}

bool RigidPartition::update(ContactEvents& events,const PartitionBucket* buckets,PxU32 bucketCount,
                            const PxU32* refreshed,PxU32 refreshCount,bool* unchanged)
{
    if(unchanged) *unchanged=false;
    typedef IG::Edge Edge;
    const IG::IslandSim& sim=islands.getAccurateIslandSim();
    IG::GPUExternalData* data=sim.mGpuData;
    State& old=states[front];
    State& next=states[front^1];
    const PxU32 edges=islands.getNbEdgeHandles();
    if(!data || (graph && data!=graph) || data->getEdgeNodeIndexPtr()!=old.indices.begin() ||
       (bucketCount && !buckets) || (refreshCount && !refreshed) ||
       edges>data->mFirstPartitionEdges.size()) return false;
    if(!events.getNbLostFoundPatchManagers() && !data->getNbDestroyedPartitionEdges() && !refreshCount &&
       !sim.getNbActivatedEdges(Edge::eCONSTRAINT) && !sim.getNbDeactivatingEdges(Edge::eCONSTRAINT) &&
       !sim.getNbActivatedEdges(Edge::eCONTACT_MANAGER) && !sim.getNbDeactivatingEdges(Edge::eCONTACT_MANAGER))
    {
        if(unchanged) *unchanged=true;
        return true;
    }
    if(!marked.resizeAndClear(edges)) return false;
    dirty.clear();
    // CUDA processes patch changes against the pre-second-pass active
    // bitmap. Newly touching edges then enter in island activation order,
    // which can be the reverse of narrow-phase manager order.
    const PxU32 activated=sim.getNbActivatedEdges(Edge::eCONTACT_MANAGER);
    const auto* activatedIds=sim.getActivatedEdges(Edge::eCONTACT_MANAGER);
    for(PxU32 i=0;i<activated;++i)
    {
        if(activatedIds[i]>=edges) return false;
        marked.set(activatedIds[i]);
    }
    for(PxU32 i=0;i<events.getNbLostFoundPatchManagers();++i)
    {
        PxsContactManager& manager=*events.getLostFoundPatchManagers()[i];
        const PxcNpWorkUnit& unit=manager.getWorkUnit();
        if(unit.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE)
        {
            if(unit.mEdgeIndex<old.heads.size() && old.heads[unit.mEdgeIndex]!=none &&
               !mark(unit.mEdgeIndex)) return false;
            continue;
        }
        if(!mark(unit.mEdgeIndex)) return false;
        if(islands.getContactManager(unit.mEdgeIndex)!=&manager) continue;
        const PxsContactManagerOutput* out=lookup(buckets,bucketCount,manager);
        if(!out || out->nbPatches!=events.getLostFoundPatchOutputCounts()[i].nbPatches) return false;
    }
    for(PxU32 i=0;i<activated;++i) marked.reset(activatedIds[i]);
    for(PxU32 i=0;i<data->getNbDestroyedPartitionEdges();++i)
    {
        const PartitionEdge* e=data->getDestroyedPartitionEdges()[i];
        if(!e || e->mUniqueIndex>=old.slots.size() || e!=&old.slots[e->mUniqueIndex].edge ||
           !mark(e->getEdgeIndex())) return false;
    }
    const PxU32 deactivating=sim.getNbDeactivatingEdges(Edge::eCONTACT_MANAGER);
    const PxU32* sleeping=sim.getDeactivatingEdges(Edge::eCONTACT_MANAGER);
    for(PxU32 i=0;i<sim.getNbDeactivatingEdges(Edge::eCONSTRAINT);++i)
        if(!mark(sim.getDeactivatingEdges(Edge::eCONSTRAINT)[i])) return false;
    for(PxU32 i=0;i<sim.getNbActivatedEdges(Edge::eCONSTRAINT);++i)
        if(!mark(sim.getActivatedEdges(Edge::eCONSTRAINT)[i])) return false;
    for(PxU32 i=0;i<deactivating;++i) if(!mark(sleeping[i])) return false;
    for(PxU32 i=0;i<refreshCount;++i) if(!mark(refreshed[i])) return false;
    for(PxU32 i=0;i<activated;++i) if(!mark(activatedIds[i])) return false;
    if(dirty.empty()) return true;

    // Never overwrite a foreign owner's lists or resurrect a detached
    // head if its destruction notification went missing.
    for(PxU32 i=0;i<edges;++i)
    {
        const PartitionEdge* actual=data->getFirstPartitionEdge(i);
        const PartitionEdge* expected=i<old.heads.size() && old.heads[i]!=none ?
                                      &old.slots[old.heads[i]].edge : NULL;
        if(actual!=expected && (actual || !marked.test(i))) return false;
    }
    if(!next.copy(old,edges,sim.getNbNodes())) return false;
    const PxBitMap& active=data->getActiveContactManagerBitmap();
    // The SDK uses a single untyped pointer table for both edge kinds.
    // A recycled handle can change kind between destruction and activation.
    const auto isJoint=[&](PxU32 id) {
        return id<sim.getNbEdges() && sim.getEdge(id).getEdgeType()==Edge::eCONSTRAINT;
    };
    // Remove all obsolete claims before coloring any newly active edges.
    for(PxU32 i=0;i<dirty.size();++i)
    {
        const PxU32 id=dirty[i],head=next.heads[id];
        const PartitionEdge* published=data->getFirstPartitionEdge(id);
        PxsContactManager* manager=isJoint(id) ? NULL : islands.getContactManager(id);
        PxU32 retain=0;
        if(manager && !(manager->getWorkUnit().mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE))
        {
            const PxcNpWorkUnit& unit=manager->getWorkUnit();
            const PxsContactManagerOutput* output=lookup(buckets,bucketCount,*manager);
            if(!output || unit.mEdgeIndex!=id) return false;
            if(published && published->isContact() && active.boundedTest(id) && islands.isEdgeConnected(id) &&
               old.indices[head]==unit.mNpIndex &&
               published->mNode0==sim.mCpuData.getNodeIndex1(id) && published->mNode1==sim.mCpuData.getNodeIndex2(id) &&
               bool(published->hasInfiniteMass0())==bool(sim.getNode(published->mNode0).isKinematic()) &&
               bool(published->hasThreshold())==bool(unit.mFlags&PxcNpWorkUnitFlag::eFORCE_THRESHOLD) &&
               bool(published->hasInfiniteMass1())==(!published->mNode1.isValid() || sim.getNode(published->mNode1).isKinematic()))
                retain=getVulkanPatchCount(*output);
        }
        if(!next.trim(id,retain)) return false;
    }
    // Upstream activates joints before contacts. A world anchor on B uses
    // the static joint list. World A and moving infinite-mass actors keep
    // their original order and do not consume a dynamic partition bit.
    for(PxU32 i=0;i<dirty.size();++i)
    {
        const PxU32 id=dirty[i];
        if(!isJoint(id) || !islands.isEdgeConnected(id) || !sim.getEdge(id).isActive()) continue;
        const Dy::Constraint* joint=islands.getConstraint(id);
        const PxNodeIndex a=sim.mCpuData.getNodeIndex1(id),b=sim.mCpuData.getNodeIndex2(id);
        const auto valid=[&](PxNodeIndex n) {
            return !n.isValid() || (n.index()<sim.getNbNodes() && (acceptLinks || !n.isArticulation()) &&
                sim.getNode(n).mType==(n.isArticulation()?IG::Node::eARTICULATION_TYPE:IG::Node::eRIGID_BODY_TYPE));
        };
        if(!joint || joint->index==none || !valid(a) || !valid(b) || a==b) return false;
        const bool fixedA=!a.isValid() || sim.getNode(a).isKinematic();
        const bool fixedB=!b.isValid() || sim.getNode(b).isKinematic();
        if((fixedA && fixedB) || !next.add(id,0,a,b,!a.isArticulation() && b.isStaticBody(),joint->index,false,true,fixedA,fixedB))
            return false;
    }
    for(PxU32 i=0;i<dirty.size();++i)
    {
        const PxU32 id=dirty[i];
        if(isJoint(id)) continue;
        PxsContactManager* manager=islands.getContactManager(id);
        if(!active.boundedTest(id) || !islands.isEdgeConnected(id) || !manager) continue;
        const PxcNpWorkUnit& unit=manager->getWorkUnit();
        if(unit.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE) continue;
        const PxNodeIndex a=sim.mCpuData.getNodeIndex1(id),b=sim.mCpuData.getNodeIndex2(id);
        const bool link=a.isArticulation() || b.isArticulation();
        const auto valid=[&](PxNodeIndex node)
        {
            return node.index()<sim.getNbNodes() && sim.getNode(node).mType==
                (node.isArticulation()?IG::Node::eARTICULATION_TYPE:IG::Node::eRIGID_BODY_TYPE);
        };
        if((link && !acceptLinks) || !valid(a) || (b.isValid() && !valid(b)) || a==b) return false;
        const bool fixedA=sim.getNode(a).isKinematic(),fixedB=!b.isValid() || sim.getNode(b).isKinematic();
        if(fixedA && (!link || fixedB)) return false;
        const PxU32 patches=getVulkanPatchCount(*lookup(buckets,bucketCount,*manager));
        const PxU32 start=next.heads[id]==none ? 0 : next.slots[next.heads[id]].patch+1;
        for(PxU32 j=start;j<patches;++j)
            if(!next.add(id,j,a,b,!link && fixedB,unit.mNpIndex,(unit.mFlags&PxcNpWorkUnitFlag::eFORCE_THRESHOLD)!=0,
                         false,fixedA,fixedB))
                return false;
    }

    // Link only after all allocations have finished. Keep old graph and
    // friction history intact if any validation or allocation failed.
    for(PxU32 i=0;i<next.slots.size();++i)
    {
        Slot& s=next.slots[i];
        s.edge.mNextPatch=s.next==none ? NULL : &next.slots[s.next].edge;
    }
    for(PxU32 i=0;i<deactivating;++i)
    {
        const PxU32 id=sleeping[i];
        if(isJoint(id)) continue;
        PxsContactManager* cm=islands.getContactManager(id);
        if(!cm || id>=old.heads.size() || old.heads[id]==none ||
           (cm->getWorkUnit().mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE)) continue;
        PxsContactManagerOutput* out=lookup(buckets,bucketCount,*cm);
        out->prevPatches=out->nbPatches;
        cm->getWorkUnit().mFrictionPatchCount=0;
    }
    for(PxU32 i=0;i<next.heads.size();++i)
        data->setFirstPartitionEdge(i,next.heads[i]==none ? NULL : &next.slots[next.heads[i]].edge);
    data->setEdgeNodeIndexPtr(next.indices.begin());
    data->clearDestroyedPartitionEdges();
    graph=data;
    front^=1;
    return true;
}

const PartitionEdge* RigidPartition::linkEdge(PxU32 id) const
{
    const State& s=states[front];
    if(id>=s.slots.size() || s.indices[id]==none) return NULL;
    const PartitionEdge& e=s.slots[id].edge;
    return (e.isArticulation0() || e.isArticulation1()) ? &e : NULL;
}

PxU32 RigidPartition::patchIndex(PxU32 id) const
{
    return linkEdge(id) ? states[front].slots[id].patch : none;
}

bool RigidPartition::plan(TgsPartitionPlan& result,PxU32 limit,LinkPlan* links)
{
    if(!limit || limit>32 || (limit&(limit-1))) return false;
    const State& s=states[front];
    if(s.linkCount && !links) return false;
    PxU32 n=s.groups.size();
    while(n && s.groups[n-1].empty()) --n;
    PxU32 m=s.linkGroups.size();
    while(m && s.linkGroups[m-1].empty()) --m;
    const PxU32 total=PxMax(n,m);
    if(!n) result.staticOnly(m?limit:1,PxMax(1u,(m+limit-1)/limit));
    else
    {
        if(!counts.resize(total)) return false;
        for(PxU32 i=0;i<total;++i) counts[i]=i<n?s.groups[i].size():0;
        if(!result.build(counts.begin(),total,limit)) return false;
    }
    if(!links) return true;
    links->width=limit;
    links->slabs=PxMax(1u,(total+limit-1)/limit);
    links->ids.clear();
    links->jointLanes.clear();
    links->ends.clear();
    links->selfCount=links->staticCount=0;
    if(!s.linkCount) return true;
    if(!links->ids.reserve(s.linkCount) || !links->ends.reserve(PxMin(total,limit))) return false;
    for(PxU32 i=0;i<PxMin(total,limit);++i)
    {
        for(PxU32 j=i;j<m;j+=limit)
            for(PxU32 id:s.linkGroups[j]) links->ids.pushBack(id);
        links->ends.pushBack(links->ids.size());
    }
    // SceneArticulations flattens the active trees in island order.
    const IG::IslandSim& sim=islands.getAccurateIslandSim();
    const PxU32 trees=sim.getNbActiveNodes(IG::Node::eARTICULATION_TYPE);
    const auto* active=sim.getActiveNodes(IG::Node::eARTICULATION_TYPE);
    for(PxU32 pass=0;pass<2;++pass)
    {
        const PxU32 first=links->ids.size();
        for(PxU32 i=0;i<trees;++i)
        {
            if(active[i].index()>=s.nodes.size()) continue;
            const auto& node=s.nodes[active[i].index()];
            if(!pass)
            {
                for(PxU32 id:node.selfContacts) links->ids.pushBack(id);
                for(PxU32 id:node.selfJoints) links->ids.pushBack(id);
                continue;
            }
            // Merge the two independently capped lists. The in-tree
            // solver visits each link's joints before its contacts.
            PxU32 j=0;
            const auto local=[&](PxU32 id) {
                const auto& e=s.slots[id].edge;
                return (e.isArticulation0()?e.mNode0:e.mNode1).articulationLinkId();
            };
            for(PxU32 id:node.statics)
            {
                while(j<node.staticJoints.size() && local(node.staticJoints[j])<=local(id))
                    links->ids.pushBack(node.staticJoints[j++]);
                links->ids.pushBack(id);
            }
            while(j<node.staticJoints.size()) links->ids.pushBack(node.staticJoints[j++]);
        }
        (pass?links->staticCount:links->selfCount)=links->ids.size()-first;
    }
    for(PxU32 i=0;i<links->ids.size();++i)
        if(!s.slots[links->ids[i]].edge.isContact())
        {
            if(!room(links->jointLanes)) return false;
            links->jointLanes.pushBack(i);
        }
    return links->ids.size()==s.linkCount;
}

bool RigidPartition::gather(TgsBodySlot* slots,PxU32 slotCount,PxU32 start,PxU32 bodies)
{
    const IG::IslandSim& sim=islands.getAccurateIslandSim();
    if(!slots || !start || PxU64(start)+bodies>slotCount || start-1!=sim.getNbActiveKinematics() ||
       bodies!=sim.getNbActiveNodes(IG::Node::eRIGID_BODY_TYPE) || !byNode.resize(sim.getNbNodes(),none) ||
       !mappedNodes.reserve(start+bodies-1)) return false;
    const PxNodeIndex* k=sim.getActiveKinematics();
    const PxNodeIndex* d=sim.getActiveNodes(IG::Node::eRIGID_BODY_TYPE);
    for(PxU32 previous:mappedNodes)
        if(previous<byNode.size()) byNode[previous]=none;
    mappedNodes.clear();
    for(PxU32 i=1;i<start+bodies;++i)
    {
        const PxNodeIndex node=i<start ? k[i-1] : d[i-start];
        if(node.index()>=byNode.size() || byNode[node.index()]!=none || node.isArticulation() ||
           sim.getNode(node).mType!=IG::Node::eRIGID_BODY_TYPE ||
           bool(sim.getNode(node).isKinematic())!=(i<start)) return false;
        byNode[node.index()]=i;
        mappedNodes.pushBack(node.index());
    }
    slots[0].node=none;
    slots[0].interactions=slots[0].staticTouches=0;
    for(PxU32 i=1;i<start+bodies;++i)
    {
        const PxNodeIndex node=i<start ? k[i-1] : d[i-start];
        slots[i].node=node.index();
        slots[i].interactions=i<start ? 0 : interactions(node.index());
        slots[i].staticTouches=i<start ? 0 : sim.getIslandStaticTouchCount(node);
    }
    return true;
}

bool RigidPartition::route(const PartitionEdge& e,const PxU32* mapping,PxU32 count,PxU32 start,
                           PxU32 bodies,TgsManifold& m,const PxContactPatch* patch,
                           const LinkRange* links,PxU32 width) const
{
    const State& s=states[front];
    const PxU32 uid=e.mUniqueIndex;
    if(!e.isContact() || uid>=s.slots.size() || &s.slots[uid].edge!=&e || s.indices[uid]==none ||
       !mapping || e.mNode0.index()>=count || (e.mNode1.isValid() && e.mNode1.index()>=count)) return false;
    PxsContactManager* cm=islands.getContactManager(e.getEdgeIndex());
    if(!cm || cm->getWorkUnit().mNpIndex!=s.indices[uid]) return false;
    const PxcNpWorkUnit& u=cm->getWorkUnit();
    if((u.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE) ||
       (!patch && (u.mFlags&PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT)) ||
       (patch && (patch->internalFlags&PxContactPatch::eREGENERATE_PATCHES))) return false;
    const bool extended=e.isArticulation0() || e.isArticulation1();
    if(extended && (!links || !width || width>32 || (width&(width-1)))) return false;
    auto solverId=[&](PxNodeIndex node,bool fixed)
    {
        if(!node.isValid()) return 0u;
        if(node.isArticulation())
        {
            const LinkRange range=links[node.index()];
            const PxU32 local=node.articulationLinkId();
            const PxU64 index=PxU64(start)+bodies+range.first+local;
            return local<range.count && index<none?PxU32(index):none;
        }
        const PxU32 id=mapping[node.index()];
        return (fixed ? id && id<start : id>=start && id-start<bodies) ? id : none;
    };
    const PxU32 a=solverId(e.mNode0,e.hasInfiniteMass0()!=0),b=solverId(e.mNode1,e.hasInfiniteMass1()!=0);
    if(!start || a==none || b==none || a==b) return false;
    m.bodyA=a;
    m.bodyB=b;
    const PxU32 partition=s.slots[uid].partition;
    m.partition=extended && partition!=none ? partition/width : partition;
    m.entry=s.slots[uid].entry;
    m.manager=PxsContactManagerBase::computeIndexFromId(u.mNpIndex);
    m.flags=PxU32(e.hasThreshold()!=0) | ((u.mFlags&PxcNpWorkUnitFlag::eDISABLE_STRONG_FRICTION) ? 4u : 0u);
    m.scales={1,1,1,1};
    if(patch)
    {
        // Enabling the callback does not imply a target velocity. Use the
        // flags and mass ratios left by actual patch modification.
        if(patch->internalFlags&PxContactPatch::eHAS_TARGET_VELOCITY) m.flags|=6;
        m.count=0;
        if(!(patch->internalFlags&PxContactPatch::eFORCE_NO_RESPONSE))
        {
            const PxConstraintInvMassScale& v=patch->mMassModification;
            m.scales={v.linear0,v.angular0,v.linear1,v.angular1};
            m.count=patch->nbContacts;
            m.normalRestitution={patch->normal.x,patch->normal.y,patch->normal.z,patch->restitution};
            m.material={u.mRestDistance,patch->staticFriction,patch->dynamicFriction,patch->damping};
            if(patch->materialFlags&PxMaterialFlag::eDISABLE_FRICTION) m.flags|=8;
            if(patch->materialFlags&PxMaterialFlag::eCOMPLIANT_ACCELERATION_SPRING) m.flags|=16;
        }
    }
    if(!u.getDominance0()) m.scales.x=m.scales.y=0;
    if(!u.getDominance1()) m.scales.z=m.scales.w=0;
    m.material.x=u.mRestDistance;
    m.torsionRadius=u.mTorsionalPatchRadius;
    m.minRadius=u.mMinTorsionalPatchRadius;
    return true;
}

bool RigidPartition::routeJoint(const PartitionEdge& e,const PxU32* mapping,PxU32 count,PxU32 start,
                                PxU32 bodies,PxU32 job,PxU32 rows,TgsManifold& m,
                                const LinkRange* links,PxU32 width) const
{
    const State& s=states[front];
    const PxU32 uid=e.mUniqueIndex;
    if(e.isContact() || uid>=s.slots.size() || &s.slots[uid].edge!=&e || s.indices[uid]==none ||
       !mapping || !start || job==none || rows>TgsJointHeader::MaxRows) return false;
    const IG::IslandSim& sim=islands.getAccurateIslandSim();
    const PxU32 id=e.getEdgeIndex();
    if(id>=sim.getNbEdges() || sim.getEdge(id).getEdgeType()!=IG::Edge::eCONSTRAINT ||
       !sim.getEdge(id).isActive() || !islands.isEdgeConnected(id)) return false;
    const Dy::Constraint* joint=islands.getConstraint(id);
    if(!joint || joint->index!=s.indices[uid]) return false;
    const auto solverId=[&](PxNodeIndex node,bool fixed) -> PxU32 {
        if(!node.isValid()) return fixed ? 0 : none;
        if(node.index()>=count) return none;
        if(node.isArticulation())
        {
            if(!links || !width || width>32 || (width&(width-1))) return none;
            const LinkRange range=links[node.index()];
            const PxU32 local=node.articulationLinkId();
            const PxU64 index=PxU64(start)+bodies+range.first+local;
            return local<range.count && index<none?PxU32(index):none;
        }
        const PxU32 body=mapping[node.index()];
        return (fixed ? body>0 && body<start : body>=start && body-start<bodies) ? body : none;
    };
    const PxU32 a=solverId(e.mNode0,e.hasInfiniteMass0()!=0),b=solverId(e.mNode1,e.hasInfiniteMass1()!=0);
    if(a==none || b==none || a==b) return false;
    m=TgsManifold();
    m.bodyA=a; m.bodyB=b;
    m.flags=TgsJointHeader::Joint;
    m.partition=s.slots[uid].partition;
    if(links && m.partition!=none) m.partition/=width;
    m.entry=s.slots[uid].entry;
    m.jointIndex=job;
    m.count=rows;
    return true;
}
} }
