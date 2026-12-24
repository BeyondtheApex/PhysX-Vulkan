// SPDX-License-Identifier: Apache-2.0
#include "VolumeFilter.h"
#include "NpDeformableVolume.h"
#include "NpActor.h"
#include "PxRigidActor.h"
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
    NpDeformableVolume* owner[2]={};
    PxRigidActor* rigid=nullptr;
    PxU32 rigidSide=0;
    bool bound=false;
    VolumeFilter():PxDeformableElementFilter(PxConcreteType::eDEFORMABLE_ELEMENT_FILTER,
        PxBaseFlag::eOWNS_MEMORY|PxBaseFlag::eIS_RELEASABLE) {}
    void getActors(PxActor*& first,PxActor*& second) const override
    {
        first=owner[0];
        second=owner[1];
        if(rigid) (rigidSide?second:first)=rigid;
    }
    void release() override
    {
        for(auto* actor:owner)
        {
            if(actor && actor->isAPIWriteForbidden())
            {
                invalid("Cannot release a filter while simulation is running.");
                return;
            }
        }
        if(rigid)
        {
            NP_WRITE_CHECK(NpActor::getFromPxActor(*rigid).getNpScene());
            if(NpActor::getFromPxActor(*rigid).isAPIWriteForbidden())
            {
                invalid("Cannot release a filter while simulation is running.");
                return;
            }
            NpActor::getFromPxActor(*rigid).removeConnector(*rigid,NpConnectorType::eElementFilter,this,"Missing rigid element filter.");
        }
        for(PxU32 side=0;side<2;++side)
        {
            if(!owner[side] || (side && owner[0]==owner[1])) continue;
            NP_WRITE_CHECK(owner[side]->getNpScene());
            auto& state=owner[side]->vulkan();
            state.filters.findAndReplaceWithLast(this);
            ++state.filterRevision;
        }
        NpFactory::getInstance().untrackVulkanFilter(this);
        PX_DELETE_THIS;
    }
    bool load(const PxDeformableElementFilterData& data,const PxU32 limit[2])
    {
        const auto* sizes=data.groupElementCounts;
        const auto* ids=data.groupElementIndices;
        const PxU32 groups=PxMax(sizes[0].count,sizes[1].count);
        for(PxU32 side=0;side<2;++side)
        {
            if(!valid(sizes[side]) || !valid(ids[side]) || (sizes[side].count && sizes[side].count!=groups))
                return invalid("Invalid group counts or strides.");
            for(PxU32 j=0;j<ids[side].count;++j)
                if(ids[side].at(j)>=limit[side]) return invalid("Collision tetrahedron index out of range.");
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
            if(rigid && !n[1-rigidSide]) return invalid("Rigid filters require explicit volume elements.");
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
    NpDeformableVolume* actors[2]={};
    PxU32 limit[2]={};
    PxRigidActor* rigid=nullptr;
    PxU32 rigidSide=0;
    for(PxU32 i=0;i<2;++i)
    {
        if(data.actor[i] && (data.actor[i]->getConcreteType()==PxConcreteType::eRIGID_STATIC ||
                             data.actor[i]->getConcreteType()==PxConcreteType::eRIGID_DYNAMIC))
        {
            if(rigid || data.groupElementCounts[i].count || data.groupElementIndices[i].count)
            {
                invalid("A rigid endpoint must be paired with a volume and cannot specify elements.");
                return nullptr;
            }
            rigid=static_cast<PxRigidActor*>(data.actor[i]);
            rigidSide=i;
            NP_WRITE_CHECK(NpActor::getFromPxActor(*rigid).getNpScene());
            if(NpActor::getFromPxActor(*rigid).isAPIWriteForbidden())
            {
                invalid("Cannot create a filter while simulation is running.");
                return nullptr;
            }
            continue;
        }
        if(!data.actor[i] || data.actor[i]->getConcreteType()!=PxConcreteType::eDEFORMABLE_VOLUME)
        {
            invalid("Expected a Vulkan volume and a volume or rigid actor.");
            return nullptr;
        }
        auto& actor=*static_cast<NpDeformableVolume*>(data.actor[i]);
        actors[i]=&actor;
        NP_WRITE_CHECK(actor.getNpScene());
        if(actor.isAPIWriteForbidden())
        {
            invalid("Cannot create a filter while simulation is running.");
            return nullptr;
        }
        const auto* mesh=actor.getCollisionMesh();
        limit[i]=mesh?mesh->getNbTetrahedrons():wildcard;
    }
    auto* scene0=actors[0]?actors[0]->getNpScene():NpActor::getFromPxActor(*rigid).getNpScene();
    auto* scene1=actors[1]?actors[1]->getNpScene():NpActor::getFromPxActor(*rigid).getNpScene();
    if((!rigid && &actors[0]->vulkan().ctx!=&actors[1]->vulkan().ctx) ||
       (scene0 && scene1 && scene0!=scene1))
    {
        invalid("Volume filters require a shared device and scene.");
        return nullptr;
    }
    auto* filter=PX_NEW(VolumeFilter)();
    if(!filter) return nullptr;
    filter->rigid=rigid;
    filter->rigidSide=rigidSide;
    if(!filter->load(data,limit))
    {
        PX_DELETE(filter);
        return nullptr;
    }
    for(PxU32 i=0;i<2;++i)
    {
        filter->owner[i]=actors[i];
        if(!actors[i] || (i && actors[i]==actors[0])) continue;
        auto& state=actors[i]->vulkan();
        if(!state.filters.pushBack(filter))
        {
            if(i && actors[0]) actors[0]->vulkan().filters.findAndReplaceWithLast(filter);
            PX_DELETE(filter);
            return nullptr;
        }
        ++state.filterRevision;
    }
    if(rigid) NpActor::getFromPxActor(*rigid).addConnector(NpConnectorType::eElementFilter,filter,"Duplicate Vulkan element filter.");
    NpFactory::getInstance().trackVulkanFilter(filter);
    return filter;
}

void orphanRigidFilters(PxRigidActor& endpoint)
{
    if(endpoint.getConcreteType()!=PxConcreteType::eRIGID_STATIC &&
       endpoint.getConcreteType()!=PxConcreteType::eRIGID_DYNAMIC) return;
    auto& actor=NpActor::getFromPxActor(endpoint);
    VolumeFilter* filter=nullptr;
    while(actor.getConnectors(NpConnectorType::eElementFilter,&filter,1))
    {
        actor.removeConnector(endpoint,NpConnectorType::eElementFilter,filter,"Missing rigid element filter.");
        filter->rigid=nullptr;
        if(auto* volume=filter->owner[1-filter->rigidSide]) ++volume->vulkan().filterRevision;
    }
}

void refreshRigidFilters(NpDeformableVolume& actor)
{
    auto& state=actor.vulkan();
    for(auto* f:state.filters)
    {
        if(!f->rigid) continue;
        const bool bound=NpActor::getFromPxActor(*f->rigid).getNpScene()==actor.getNpScene();
        if(f->bound==bound) continue;
        f->bound=bound;
        ++state.filterRevision;
    }
}

bool markStaticFilters(NpDeformableVolume& actor,PxU32* faces)
{
    const auto& mesh=*static_cast<const Gu::BVTetrahedronMesh*>(actor.getCollisionMesh());
    const auto* remap=mesh.mGRB_faceRemapInverse;
    const PxU32 count=mesh.getNbTetrahedrons();
    for(const auto* f:actor.vulkan().filters)
    {
        if(!f->rigid || !f->bound || f->rigid->getConcreteType()!=PxConcreteType::eRIGID_STATIC) continue;
        for(const auto& pair:f->pairs)
        {
            const PxU32 id=f->rigidSide?pair.first:pair.second;
            if(!remap || id>=count || remap[id]>=count) return false;
            // All statics share the invalid rigid node index in the CUDA
            // filter table. Mark only static contact queries for this tet.
            faces[4*remap[id]]|=0x80000000u;
        }
    }
    return true;
}

// Use the actor identity only on the host. A scene remove/reinsert can
// replace its island node without changing its active element filters.
bool collectRigidFilters(NpDeformableVolume& actor,PxArray<RigidFilterPair>& list)
{
    const auto& mesh=*static_cast<const Gu::BVTetrahedronMesh*>(actor.getCollisionMesh());
    const auto* remap=mesh.mGRB_faceRemapInverse;
    const PxU32 count=mesh.getNbTetrahedrons();
    for(const auto* f:actor.vulkan().filters)
    {
        if(!f->rigid || !f->bound || f->rigid->getConcreteType()!=PxConcreteType::eRIGID_DYNAMIC) continue;
        for(const auto& pair:f->pairs)
        {
            const PxU32 id=f->rigidSide?pair.first:pair.second;
            if(!remap || id>=count || remap[id]>=count ||
               !list.pushBack(RigidFilterPair{reinterpret_cast<size_t>(static_cast<PxActor*>(f->rigid)),
                                              actor.vulkan().faceBase+remap[id]})) return false;
        }
    }
    return true;
}

void orphanVolumeFilters(NpDeformableVolume& actor)
{
    auto& filters=actor.vulkan().filters;
    for(auto* item:filters)
        for(auto*& endpoint:item->owner)
        {
            if(endpoint==&actor) endpoint=nullptr;
            else if(endpoint) ++endpoint->vulkan().filterRevision;
        }
    filters.clear();
}

bool collectVolumeFilters(NpDeformableVolume& actor,PxArray<VolumeFilterPair>& pairs,PxU32 worldFaces)
{
    const auto& state=actor.vulkan();
    if(!worldFaces) pairs.clear();
    if(state.filters.empty()) return true;
    const auto& mesh=*static_cast<const Gu::BVTetrahedronMesh*>(actor.getCollisionMesh());
    const auto* indices=mesh.getGpuTetrahedrons();
    const auto* remap=mesh.mGRB_faceRemapInverse;
    if(!indices || !remap) return false;
    const PxU32 t=mesh.getNbTetrahedrons();
    for(const auto* f:state.filters)
    {
        const bool self=f->owner[0]==f->owner[1];
        if(self!=(worldFaces==0)) continue;
        const bool reverse=f->owner[0]!=&actor;
        auto* other=f->owner[reverse?0:1];
        if(!other || other->getNpScene()!=actor.getNpScene()) continue;
        const auto& dst=*static_cast<const Gu::BVTetrahedronMesh*>(other->getCollisionMesh());
        const auto* targets=dst.mGRB_faceRemapInverse;
        if(!targets) return false;
        const auto expand=[&](PxU32 source,PxU32 target) {
            if(source==wildcard) return true;
            const PxU32 nt=dst.getNbTetrahedrons();
            if(source>=t || remap[source]>=t || (target!=wildcard && (target>=nt || targets[target]>=nt))) return false;
            const PxU32 key=target==wildcard?(self?wildcard:worldFaces+other->vulkan().batchIndex):
                                           (self?0:other->vulkan().faceBase)+targets[target];
            for(PxU32 i=0;i<4;++i)
            {
                const PxU32 j=4*remap[source]+i;
                const PxU32 v=mesh.has16BitIndices()?static_cast<const PxU16*>(indices)[j]:static_cast<const PxU32*>(indices)[j];
                if(v>=mesh.getNbVertices() || !pairs.pushBack(VolumeFilterPair{v+(self?0:state.collisionBase),key})) return false;
            }
            return true;
        };
        for(const auto& pair:f->pairs)
        {
            if(!reverse && !expand(pair.first,pair.second)) return false;
            if((self || reverse) && !expand(pair.second,pair.first)) return false;
        }
    }
    return worldFaces || sortVolumeFilters(pairs);
}

bool sortVolumeFilters(PxArray<VolumeFilterPair>& pairs)
{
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
