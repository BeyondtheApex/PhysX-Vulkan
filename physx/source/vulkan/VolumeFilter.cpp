// SPDX-License-Identifier: Apache-2.0
#include "VolumeFilter.h"
#include "NpDeformableVolume.h"
#include "NpScene.h"
#include "NpFactory.h"
#include "GuTetrahedronMesh.h"
#include <algorithm>

namespace physx { namespace vk {
namespace {
constexpr PxU32 wildcard=PX_MAX_NB_DEFORMABLE_VOLUME_TET;
bool invalid(const char* reason)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Vulkan element filter: %s",reason);
    return false;
}
bool valid(const PxTypedBoundedData<const PxU32>& a)
{
    return !a.count || (a.data && (!a.stride || (a.stride>=4 && a.stride%4==0)) &&
           (a.count-1)<=PX_MAX_U32/(a.stride?a.stride:4));
}
}

// Store public collision IDs until a particular cooked mesh is bound.
// Rebuilding on edits also handles shared vertices and overlapping filters
// without losing pairs when one of several owners is released.
class VolumeFilter final : public PxDeformableElementFilter, public PxUserAllocated
{
public:
    struct Pair { PxU32 first,second; };
    PxArray<Pair> pairs;
    NpDeformableVolume* owner=nullptr;
    VolumeFilter* next=nullptr;
    VolumeFilter():PxDeformableElementFilter(PxConcreteType::eDEFORMABLE_ELEMENT_FILTER,
        PxBaseFlag::eOWNS_MEMORY|PxBaseFlag::eIS_RELEASABLE) {}
    void getActors(PxActor*& first,PxActor*& second) const override
    {
        first=second=owner;
    }
    void release() override
    {
        if(owner)
        {
            NP_WRITE_CHECK(owner->getNpScene());
            if(owner->isAPIWriteForbidden())
            {
                invalid("Cannot release a filter while simulation is running.");
                return;
            }
            auto& state=owner->vulkan();
            auto** link=&state.filters;
            while(*link!=this) link=&(*link)->next;
            *link=next;
            ++state.filterRevision;
        }
        NpFactory::getInstance().untrackVulkanFilter(this);
        PX_DELETE_THIS;
    }
    bool load(const PxDeformableElementFilterData& data,PxU32 limit)
    {
        const auto* sizes=data.groupElementCounts;
        const auto* ids=data.groupElementIndices;
        const PxU32 groups=PxMax(sizes[0].count,sizes[1].count);
        for(PxU32 side=0;side<2;++side)
        {
            if(!valid(sizes[side]) || !valid(ids[side]) || (sizes[side].count && sizes[side].count!=groups))
                return invalid("Invalid group counts or strides.");
            for(PxU32 j=0;j<ids[side].count;++j)
                if(ids[side].at(j)>=limit) return invalid("Collision tetrahedron index out of range.");
        }
        PxU32 offset[2]={};
        for(PxU32 i=0;i<groups;++i)
        {
            PxU32 n[2]={};
            for(PxU32 side=0;side<2;++side)
            {
                if(sizes[side].count) n[side]=sizes[side].at(i);
                if(n[side]>ids[side].count-offset[side]) return invalid("Missing element indices.");
            }
            if(!n[0] && !n[1]) continue;
            const PxU64 add=PxU64(PxMax(1u,n[0]))*PxMax(1u,n[1]);
            if(add>PX_MAX_U32-pairs.size()) return invalid("Too many element pairs.");
            for(PxU32 a=0;a<PxMax(n[0],1u);++a)
            for(PxU32 b=0;b<PxMax(n[1],1u);++b)
            {
                Pair p={n[0]?ids[0].at(offset[0]+a):wildcard,n[1]?ids[1].at(offset[1]+b):wildcard};
                if(!pairs.pushBack(p)) return false;
            }
            offset[0]+=n[0];
            offset[1]+=n[1];
        }
        return (offset[0]==ids[0].count && offset[1]==ids[1].count) || invalid("Unused element indices.");
    }
};

PxDeformableElementFilter* createVolumeFilter(const PxDeformableElementFilterData& data)
{
    if(!data.actor[0] || data.actor[0]!=data.actor[1] ||
       data.actor[0]->getConcreteType()!=PxConcreteType::eDEFORMABLE_VOLUME)
    {
        invalid("Only self filtering on a Vulkan volume is connected.");
        return nullptr;
    }
    auto& actor=*static_cast<NpDeformableVolume*>(data.actor[0]);
    NP_WRITE_CHECK(actor.getNpScene());
    if(actor.isAPIWriteForbidden())
    {
        invalid("Cannot create a filter while simulation is running.");
        return nullptr;
    }
    const auto* mesh=actor.getShape()?actor.getCollisionMesh():nullptr;
    auto* filter=PX_NEW(VolumeFilter)();
    if(!filter || !filter->load(data,mesh?mesh->getNbTetrahedrons():wildcard))
    {
        PX_DELETE(filter);
        return nullptr;
    }
    auto& state=actor.vulkan();
    filter->owner=&actor;
    filter->next=state.filters;
    state.filters=filter;
    ++state.filterRevision;
    NpFactory::getInstance().trackVulkanFilter(filter);
    return filter;
}

void orphanVolumeFilters(NpDeformableVolume& actor)
{
    auto& head=actor.vulkan().filters;
    while(head)
    {
        auto* item=head;
        head=item->next;
        item->owner=nullptr;
        item->next=nullptr;
    }
}

bool collectVolumeFilters(NpDeformableVolume& actor,PxArray<VolumeFilterPair>& pairs)
{
    pairs.clear();
    if(!actor.vulkan().filters) return true;
    const auto& mesh=*static_cast<const Gu::BVTetrahedronMesh*>(actor.getCollisionMesh());
    const auto* indices=mesh.getGpuTetrahedrons();
    const auto* remap=mesh.mGRB_faceRemapInverse;
    if(!indices || !remap) return false;
    const PxU32 t=mesh.getNbTetrahedrons();
    const auto expand=[&](PxU32 source,PxU32 target) {
        if(source==wildcard) return true;
        if(source>=t || remap[source]>=t || (target!=wildcard && (target>=t || remap[target]>=t))) return false;
        for(PxU32 i=0;i<4;++i)
        {
            const PxU32 j=4*remap[source]+i;
            const PxU32 v=mesh.has16BitIndices()?static_cast<const PxU16*>(indices)[j]:static_cast<const PxU32*>(indices)[j];
            if(v>=mesh.getNbVertices() || !pairs.pushBack(VolumeFilterPair{v,target==wildcard?wildcard:remap[target]})) return false;
        }
        return true;
    };
    for(const auto* f=actor.vulkan().filters;f;f=f->next)
        for(const auto& pair:f->pairs)
            if(!expand(pair.first,pair.second) || !expand(pair.second,pair.first)) return false;
    if(pairs.empty()) return true;
    std::sort(pairs.begin(),pairs.end(),[](VolumeFilterPair a,VolumeFilterPair b){
        return a.vertex==b.vertex?a.tet<b.tet:a.vertex<b.vertex;
    });
    auto* end=std::unique(pairs.begin(),pairs.end(),[](VolumeFilterPair a,VolumeFilterPair b){
        return a.vertex==b.vertex && a.tet==b.tet;
    });
    return pairs.resize(PxU32(end-pairs.begin()));
}
} }
