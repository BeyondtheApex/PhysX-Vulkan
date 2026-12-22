// SPDX-License-Identifier: Apache-2.0
#include "PrimitiveManagers.h"
#include "ContactEvents.h"
#include "PxsContactManager.h"
#include "PxsPartitionEdge.h"

namespace physx { namespace vk {
bool PrimitiveManagers::reservePending()
{
    // Keep the high bit for new entries and never manufacture an invalid ID.
    const PxU32 limit=(NEW_CONTACT_MANAGER_MASK>>MaxBucketBits)-PxU32(mBucketId==((1u<<MaxBucketBits)-1));
    if(pending.size()>=limit) return false;
    return pending.size()<pending.capacity() ||
           pending.reserve(PxMin(limit,PxMax(16u,pending.size()*2)));
}

void PrimitiveManagers::append(PxsContactManager& manager,PrimitiveRemap source)
{
    PxcNpWorkUnit& unit=manager.getWorkUnit();
    unit.mNpIndex=computeId(pending.size())|NEW_CONTACT_MANAGER_MASK;
    if(unit.mStatusFlags&PxcNpWorkUnitStatusFlag::eHAS_TOUCH)
        unit.mStatusFlags|=PxcNpWorkUnitStatusFlag::eREFRESHED_WITH_TOUCH;
    pending.pushBack(Pending{&manager,source});
}

bool PrimitiveManagers::add(PxsContactManager& manager,PxI32 touching,PxU8 patches)
{
    if(frozen || mBucketId>=(1u<<MaxBucketBits) || manager.getWorkUnit().mNpIndex!=PX_MAX_U32 ||
       count()>=(NEW_CONTACT_MANAGER_MASK>>MaxBucketBits) || !reservePending()) return false;
    append(manager,{PX_MAX_U32,ContactEvents::initialState(manager,touching,patches)});
    return true;
}

bool PrimitiveManagers::detach(PxsContactManager& manager,PrimitiveRemap& source)
{
    const PxU32 id=manager.getWorkUnit().mNpIndex;
    if(frozen || id==PX_MAX_U32 || computeBucketIndexFromId(id)!=mBucketId) return false;
    const PxU32 index=computeIndexFromId(id&~NEW_CONTACT_MANAGER_MASK);
    if(id&NEW_CONTACT_MANAGER_MASK)
    {
        if(index>=pending.size() || pending[index].manager!=&manager) return false;
        source=pending[index].source;
        pending.replaceWithLast(index);
        if(index<pending.size())
            pending[index].manager->getWorkUnit().mNpIndex=id;
    }
    else
    {
        if(index>=resident.size() || resident[index]!=&manager) return false;
        source={index,0};
        resident[index]=NULL;
        ++holes;
    }
    manager.getWorkUnit().mNpIndex=PX_MAX_U32;
    return true;
}
bool PrimitiveManagers::remove(PxsContactManager& manager)
{
    PrimitiveRemap unused;
    return detach(manager,unused);
}
bool PrimitiveManagers::refresh(PxsContactManager& manager)
{
    if(frozen || (!(manager.getWorkUnit().mNpIndex&NEW_CONTACT_MANAGER_MASK) && !reservePending()))
        return false;
    PrimitiveRemap source;
    if(!detach(manager,source)) return false;
    append(manager,source);
    return true;
}

namespace {
bool needsUpdate(const PxcNpWorkUnit& unit,PxU32 destination)
{
    const PxU32 mask=(unit.mNpIndex&PxsContactManagerBase::NEW_CONTACT_MANAGER_MASK) ?
        PxcNpWorkUnitStatusFlag::eREFRESHED_WITH_TOUCH : PxcNpWorkUnitStatusFlag::eHAS_TOUCH;
    return unit.mNpIndex!=destination && (unit.mStatusFlags&mask) &&
           !(unit.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE);
}
}

bool PrimitiveManagers::prepare(const IG::GPUExternalData* edges,PxU32 indexCapacity)
{
    if(frozen || mBucketId>=(1u<<MaxBucketBits)) return false;
    const PxU32 n=count(),kept=resident.size()-holes;
    if(!next.resizeUninitialized(n) || !moves.resizeUninitialized(n)) return false;
    // Match removeLostPairsInternal: fill the holes in ascending order
    // with surviving tail slots in ascending order. Never move a pair twice.
    PxU32 tail=kept;
    for(PxU32 i=0;i<kept;++i)
    {
        PxU32 old=i;
        if(!resident[i])
        {
            while(tail<resident.size() && !resident[tail]) ++tail;
            if(tail==resident.size()) return false;
            old=tail++;
        }
        next[i]=resident[old];
        moves[i]={old,0};
    }
    for(PxU32 i=0;i<pending.size();++i)
    {
        next[kept+i]=pending[i].manager;
        moves[kept+i]=pending[i].source;
    }
    // Validate before the GPU can consume the plan. Each patch belongs to
    // the same island edge but has its own partition index.
    if(edges && edges->getEdgeNodeIndexPtr())
    {
        for(PxU32 i=0;i<n;++i)
        {
            const PxcNpWorkUnit& unit=next[i]->getWorkUnit();
            if(!needsUpdate(unit,computeId(i))) continue;
            if(unit.mEdgeIndex>=edges->mFirstPartitionEdges.size()) return false;
            PxU32 remaining=indexCapacity;
            for(const PartitionEdge* e=edges->getFirstPartitionEdge(unit.mEdgeIndex);e;e=e->mNextPatch)
            {
                if(!remaining || e->mUniqueIndex>=indexCapacity || e->getEdgeIndex()!=unit.mEdgeIndex)
                    return false;
                --remaining;
            }
        }
    }
    partitions=edges;
    frozen=true;
    return true;
}

bool PrimitiveManagers::finish(PxU32 status)
{
    if(!frozen) return false;
    frozen=false;
    if(status) return false; // GPU validation kept all previous slots intact
    resident.swap(next);
    for(PxU32 i=0;i<resident.size();++i)
    {
        PxcNpWorkUnit& unit=resident[i]->getWorkUnit();
        const PxU32 destination=computeId(i);
        if(unit.mNpIndex==destination) continue;
        const bool update=needsUpdate(unit,destination);
        if(unit.mNpIndex&NEW_CONTACT_MANAGER_MASK)
            unit.mStatusFlags&=~PxcNpWorkUnitStatusFlag::eREFRESHED_WITH_TOUCH;
        unit.mNpIndex=destination;
        if(update) processPartitionEdges(partitions,unit);
    }
    holes=0;
    pending.clear();
    return true;
}
} }
