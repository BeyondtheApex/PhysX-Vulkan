// SPDX-License-Identifier: Apache-2.0
#include "VolumeFilter.h"
#include "SurfaceSelf.h"
#include "foundation/PxHashMap.h"
#include "NpDeformableVolume.h"
#include "NpActor.h"
#include "NpDeformableSurface.h"
#include "GuTriangleMesh.h"
#include "geometry/PxTriangleMeshGeometry.h"
#include "PxRigidActor.h"
#include "NpScene.h"
#include "NpFactory.h"
#include "GuTetrahedronMesh.h"
#include <algorithm>

namespace physx { namespace vk {
namespace {
constexpr PxU32 wildcard=PX_MAX_NB_DEFORMABLE_VOLUME_TET;
bool rigidEndpoint(const PxActor& actor)
{
    const auto type=actor.getConcreteType();
    return type==PxConcreteType::eRIGID_STATIC || type==PxConcreteType::eRIGID_DYNAMIC ||
           type==PxConcreteType::eARTICULATION_LINK;
}
bool invalid(const char* reason)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Vulkan element filter: %s",reason);
    return false;
}
bool valid(const PxTypedBoundedData<const PxU32>& a)
{
    return !a.count || (a.data && reinterpret_cast<size_t>(a.data)%alignof(PxU32)==0 &&
           (!a.stride || (a.stride>=4 && a.stride%4==0)) &&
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
    NpDeformableSurface* surfaces[2]={};
    PxRigidActor* rigid=nullptr;
    PxU32 rigidSide=0;
    bool bound=false;
    VolumeFilter():PxDeformableElementFilter(PxConcreteType::eDEFORMABLE_ELEMENT_FILTER,
        PxBaseFlag::eOWNS_MEMORY|PxBaseFlag::eIS_RELEASABLE) {}
    void getActors(PxActor*& first,PxActor*& second) const override
    {
        first=owner[0];
        second=owner[1];
        if(surfaces[0]) first=surfaces[0];
        if(surfaces[1]) second=surfaces[1];
        if(rigid) (rigidSide?second:first)=rigid;
    }
    void release() override
    {
        for(auto* surface:surfaces) if(surface && surface->isAPIWriteForbidden())
        {
            invalid("Cannot release a surface filter during simulation.");
            return;
        }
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
        for(PxU32 side=0;side<2;++side)
        {
            auto* surface=surfaces[side];
            if(!surface || (side && surface==surfaces[0])) continue;
            NP_WRITE_CHECK(surface->getNpScene());
            auto& state=surface->vulkan();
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
        // A rigid actor has no element indices. An omitted count array
        // and one explicit zero per deformable group both mean the whole
        // actor. The bounds check below rejects any positive rigid count.
        const PxU32 groups=PxMax(sizes[0].count,sizes[1].count);
        for(PxU32 side=0;side<2;++side)
        {
            if(!valid(sizes[side]) || !valid(ids[side]) || (sizes[side].count && sizes[side].count!=groups))
                return invalid("Invalid group counts or strides.");
            for(PxU32 j=0;j<ids[side].count;++j)
                if(ids[side].at(j)>=limit[side]) return invalid("Collision element index out of range.");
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
            if(rigid && !n[1-rigidSide]) return invalid("Rigid filters require explicit deformable elements.");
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

static PxDeformableElementFilter* createSurfaceFilter(const PxDeformableElementFilterData& data,PxU32 side)
{
    auto* other=data.actor[1-side];
    const bool pair=other && other->getConcreteType()==PxConcreteType::eDEFORMABLE_SURFACE;
    auto* volume=other && other->getConcreteType()==PxConcreteType::eDEFORMABLE_VOLUME?
        static_cast<NpDeformableVolume*>(other):nullptr;
    if(!other || (!pair && !volume && (!rigidEndpoint(*other) ||
       data.groupElementIndices[1-side].count)))
    {
        invalid("Expected a surface, volume or rigid endpoint without rigid element indices.");
        return nullptr;
    }
    auto& surface=*static_cast<NpDeformableSurface*>(data.actor[side]);
    auto& target=NpActor::getFromPxActor(*other);
    NP_WRITE_CHECK(surface.getNpScene());
    NP_WRITE_CHECK(target.getNpScene());
    if(surface.isAPIWriteForbidden() || target.isAPIWriteForbidden() ||
       (surface.getNpScene() && target.getNpScene() && surface.getNpScene()!=target.getNpScene()) ||
       (volume && &volume->vulkan().ctx!=&surface.vulkan().ctx) ||
       (pair && &surface.vulkan().ctx!=&static_cast<NpDeformableSurface*>(other)->vulkan().ctx))
    {
        invalid("Surface filters require idle endpoints, a shared device and a shared scene.");
        return nullptr;
    }
    auto* filter=PX_NEW(VolumeFilter)();
    if(!filter) return nullptr;
    filter->surfaces[side]=&surface;
    if(pair) filter->surfaces[1-side]=static_cast<NpDeformableSurface*>(other);
    else if(volume) filter->owner[1-side]=volume;
    else
    {
        filter->rigid=static_cast<PxRigidActor*>(other);
        filter->rigidSide=1-side;
    }
    PxU32 limit[2]={};
    for(PxU32 i=0;i<2;++i) if(filter->surfaces[i])
    {
        const auto* shape=filter->surfaces[i]->getShape();
        const auto* mesh=shape?static_cast<const PxTriangleMeshGeometry&>(shape->getGeometry()).triangleMesh:nullptr;
        limit[i]=mesh?mesh->getNbTriangles():PX_MAX_NB_DEFORMABLE_SURFACE_TRI;
    }
    if(volume) limit[1-side]=volume->getCollisionMesh()?volume->getCollisionMesh()->getNbTetrahedrons():wildcard;
    if(!filter->load(data,limit))
    {
        PX_DELETE(filter);
        return nullptr;
    }
    for(PxU32 i=0;i<2;++i)
    {
        auto* item=filter->surfaces[i];
        if(!item || (i && item==filter->surfaces[0])) continue;
        auto& state=item->vulkan();
        if(!state.filters.pushBack(filter))
        {
            if(i && pair) filter->surfaces[0]->vulkan().filters.findAndReplaceWithLast(filter);
            PX_DELETE(filter);
            return nullptr;
        }
        ++state.filterRevision;
    }
    if(volume)
    {
        if(!volume->vulkan().filters.pushBack(filter))
        {
            surface.vulkan().filters.findAndReplaceWithLast(filter);
            PX_DELETE(filter);
            return nullptr;
        }
        ++volume->vulkan().filterRevision;
    }
    else if(!pair) target.addConnector(NpConnectorType::eElementFilter,filter,"Duplicate surface element filter.");
    NpFactory::getInstance().trackVulkanFilter(filter);
    return filter;
}

void orphanSurfaceFilters(NpDeformableSurface& surface)
{
    auto& state=surface.vulkan();
    for(auto* item:state.filters)
        for(auto*& endpoint:item->surfaces)
        {
            if(endpoint==&surface) endpoint=nullptr;
            else if(endpoint) ++endpoint->vulkan().filterRevision;
        }
    state.filters.clear();
    ++state.filterRevision;
}

// Rebase public BV4 indices to this solver's packed BV32 topology. A
// wildcard identifies just one actor, even if several meshes share a pool.
bool collectSurfacePairs(const SurfaceSelf::Body* bodies,PxU32 count,PxArray<SurfaceSelf::Key>& keys)
{
    static_assert(wildcard==PX_MAX_NB_DEFORMABLE_SURFACE_TRI,"Internal wildcard");
    constexpr PxU32 all=0x80000000u,edge=0x40000000u;
    bool any=false;
    for(PxU32 i=0;i<count && !any;++i)
        for(const auto* f:bodies[i].actor->vulkan().filters)
            if(f->surfaces[0] && f->surfaces[1]) { any=true; break; }
    if(!any) return true;
    PxHashMap<NpDeformableSurface*,PxU32> lookup(0);
    for(PxU32 i=0;i<count;++i)
        if(!lookup.insert(bodies[i].actor,i)) return false;
    for(PxU32 i=0;i<count;++i)
    {
        auto* actor=bodies[i].actor;
        for(const auto* f:actor->vulkan().filters)
        {
            if(f->surfaces[0]!=actor || !f->surfaces[1]) continue;
            const auto* found=lookup.find(f->surfaces[1]);
            if(!found) continue;
            const PxU32 endpoints[]={i,found->second};
            for(const auto& pair:f->pairs)
            {
                if(keys.size()>PX_MAX_U32-8) return invalid("Too many surface filter keys.");
                PxU32 face[2],vertices[2][3];
                const PxU32 ids[]={pair.first,pair.second};
                for(PxU32 k=0;k<2;++k)
                {
                    const auto& body=bodies[endpoints[k]];
                    if(ids[k]==wildcard)
                    {
                        face[k]=all|endpoints[k];
                        continue;
                    }
                    const auto& geo=static_cast<const PxTriangleMeshGeometry&>(body.actor->getShape()->getGeometry());
                    const auto& mesh=*static_cast<const Gu::TriangleMesh*>(geo.triangleMesh);
                    const auto* map=static_cast<const PxU32*>(mesh.mGRB_faceRemapInverse);
                    const PxU32 n=mesh.getNbTriangles();
                    if(!map || ids[k]>=n || map[ids[k]]>=n) return invalid("Invalid surface pair index.");
                    face[k]=body.first+map[ids[k]];
                    auto& v=vertices[k];
                    Gu::getVertexRefs(map[ids[k]],v[0],v[1],v[2],mesh.mGRB_triIndices,mesh.has16BitIndices());
                    for(PxU32& vertex:v)
                    {
                        if(vertex>=mesh.getNbVertices()) return false;
                        vertex+=body.base;
                    }
                }
                // Vertex queries are directional. Owned edges use the
                // triangle from which the edge query was issued.
                for(PxU32 k=0;k<2;++k)
                {
                    const PxU32 target=face[1-k];
                    if(ids[k]==wildcard)
                    {
                        if(!keys.pushBack(SurfaceSelf::Key{face[k],target})) return false;
                    }
                    else for(PxU32 vertex:vertices[k])
                        if(!keys.pushBack(SurfaceSelf::Key{vertex,target})) return false;
                    if(!keys.pushBack(SurfaceSelf::Key{edge|face[k],target})) return false;
                }
            }
        }
    }
    using Key=SurfaceSelf::Key;
    if(keys.empty()) return true;
    std::sort(keys.begin(),keys.end(),[](Key a,Key b){
        return a.source==b.source?a.target<b.target:a.source<b.source;
    });
    auto* end=std::unique(keys.begin(),keys.end(),[](Key a,Key b){
        return a.source==b.source && a.target==b.target;
    });
    return keys.resize(PxU32(end-keys.begin()));
}

bool collectSurfaceFilters(NpDeformableSurface& surface,PxArray<PxU32>& bits,PxU64& revision,
                           const PxArray<const PxRigidActor*>& drivers,PxArray<SurfaceFilterKey>& keys)
{
    auto& state=surface.vulkan();
    for(auto* f:state.filters)
    {
        const bool joined=f->rigid && NpActor::getFromPxActor(*f->rigid).getNpScene()==surface.getNpScene();
        if(f->bound==joined) continue;
        f->bound=joined;
        ++state.filterRevision;
    }
    const bool rebuild=revision!=state.filterRevision || bits.empty();
    if(!rebuild && (state.filters.empty() || drivers.empty())) return true;
    const auto& geo=static_cast<const PxTriangleMeshGeometry&>(surface.getShape()->getGeometry());
    const auto& mesh=*static_cast<const Gu::TriangleMesh*>(geo.triangleMesh);
    const auto* map=static_cast<const PxU32*>(mesh.mGRB_faceRemapInverse);
    const PxU32 n=mesh.getNbTriangles();
    PxArray<PxU32> next;
    if(rebuild && !next.resize((state.vertices+31)/32,0u)) return false;
    // The original controller expands each filtered triangle to its three
    // vertices. All static targets share the invalid rigid node index.
    for(const auto* f:state.filters) if(f->rigid && f->bound)
    {
        PxU32 driver=0;
        if(f->rigid->getConcreteType()!=PxConcreteType::eRIGID_STATIC)
        {
            // Slots are local to this frame. Filtered shapes, removal or
            // reinsertion can renumber them without changing the filters.
            const auto* at=drivers.find(f->rigid);
            if(at==drivers.end()) continue;
            driver=1+PxU32(at-drivers.begin());
        }
        else if(!rebuild) continue;
        for(const auto& pair:f->pairs)
        {
            const PxU32 id=f->rigidSide?pair.first:pair.second;
            if(!map || id>=n || map[id]>=n) return invalid("Invalid surface filter triangle index.");
            PxU32 v[3];
            Gu::getVertexRefs(map[id],v[0],v[1],v[2],mesh.mGRB_triIndices,mesh.has16BitIndices());
            for(PxU32 vertex:v)
            {
                if(vertex>=state.vertices) return false;
                if(!driver) next[vertex/32]|=1u<<(vertex%32);
                else if(!keys.pushBack(SurfaceFilterKey{driver,vertex})) return false;
            }
        }
    }
    if(keys.size()>1)
    {
        std::sort(keys.begin(),keys.end(),[](SurfaceFilterKey a,SurfaceFilterKey b){
            return a.driver==b.driver?a.vertex<b.vertex:a.driver<b.driver;
        });
        auto* end=std::unique(keys.begin(),keys.end(),[](SurfaceFilterKey a,SurfaceFilterKey b){
            return a.driver==b.driver && a.vertex==b.vertex;
        });
        keys.forceSize_Unsafe(PxU32(end-keys.begin()));
    }
    if(rebuild) bits.swap(next);
    revision=state.filterRevision;
    return true;
}

PxDeformableElementFilter* createVolumeFilter(const PxDeformableElementFilterData& data)
{
    for(PxU32 i=0;i<2;++i)
        if(data.actor[i] && data.actor[i]->getConcreteType()==PxConcreteType::eDEFORMABLE_SURFACE)
            return createSurfaceFilter(data,i);
    NpDeformableVolume* actors[2]={};
    PxU32 limit[2]={};
    PxRigidActor* rigid=nullptr;
    PxU32 rigidSide=0;
    for(PxU32 i=0;i<2;++i)
    {
        if(data.actor[i] && rigidEndpoint(*data.actor[i]))
        {
            if(rigid || data.groupElementIndices[i].count)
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
    if(!rigidEndpoint(endpoint)) return;
    auto& actor=NpActor::getFromPxActor(endpoint);
    VolumeFilter* filter=nullptr;
    while(actor.getConnectors(NpConnectorType::eElementFilter,&filter,1))
    {
        actor.removeConnector(endpoint,NpConnectorType::eElementFilter,filter,"Missing rigid element filter.");
        filter->rigid=nullptr;
        if(auto* surface=filter->surfaces[1-filter->rigidSide]) ++surface->vulkan().filterRevision;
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
// VolumeRigid::Shape::driverKey identifies each link separately, just
// as the original PxNodeIndex includes the link ID as well as the tree.
bool collectRigidFilters(NpDeformableVolume& actor,PxArray<RigidFilterPair>& list)
{
    const auto& mesh=*static_cast<const Gu::BVTetrahedronMesh*>(actor.getCollisionMesh());
    const auto* remap=mesh.mGRB_faceRemapInverse;
    const PxU32 count=mesh.getNbTetrahedrons();
    for(const auto* f:actor.vulkan().filters)
    {
        if(!f->rigid || !f->bound || f->rigid->getConcreteType()==PxConcreteType::eRIGID_STATIC) continue;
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
        if(!self && other->vulkan().batchIndex==PX_MAX_U32) continue;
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

// Each shape pair owns one sorted slice. Keep wildcards sparse even for
// large collision meshes. The public indices address BV4, not BV32.
bool collectMixedFilters(NpDeformableSurface& surface,NpDeformableVolume& volume,PxArray<VolumeFilterPair>& pairs)
{
    pairs.clear();
    const auto& geo=static_cast<const PxTriangleMeshGeometry&>(surface.getShape()->getGeometry());
    const auto& mesh=*static_cast<const Gu::TriangleMesh*>(geo.triangleMesh);
    const auto& tet=*static_cast<const Gu::BVTetrahedronMesh*>(volume.getCollisionMesh());
    const auto* map=static_cast<const PxU32*>(mesh.mGRB_faceRemapInverse);
    const auto* remap=tet.mGRB_faceRemapInverse;
    for(const auto* f:surface.vulkan().filters)
    {
        const bool reverse=f->surfaces[0]!=&surface;
        if(f->owner[reverse?0:1]!=&volume) continue;
        for(const auto& pair:f->pairs)
        {
            const PxU32 tri=reverse?pair.second:pair.first,cell=reverse?pair.first:pair.second;
            if(cell!=wildcard && (!remap || cell>=tet.getNbTetrahedrons() || remap[cell]>=tet.getNbTetrahedrons())) return false;
            const PxU32 key=cell==wildcard?PX_MAX_U32:remap[cell];
            if(tri==wildcard)
            {
                if(!pairs.pushBack(VolumeFilterPair{PX_MAX_U32,key})) return false;
                continue;
            }
            if(!map || tri>=mesh.getNbTriangles() || map[tri]>=mesh.getNbTriangles()) return false;
            PxU32 ids[3];
            Gu::getVertexRefs(map[tri],ids[0],ids[1],ids[2],mesh.mGRB_triIndices,mesh.has16BitIndices());
            for(PxU32 id:ids)
                if(id>=surface.vulkan().vertices || !pairs.pushBack(VolumeFilterPair{id,key})) return false;
        }
    }
    return sortVolumeFilters(pairs);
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
