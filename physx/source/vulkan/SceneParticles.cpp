// SPDX-License-Identifier: Apache-2.0
#include "SceneParticles.h"
#include "SceneSurfaces.h"
#include "foundation/PxSort.h"
#include "ConvexHull.h"
#include "SceneMeshes.h"
#include "SceneSDF.h"
#include "SceneArticulations.h"
#include "geometry/PxTriangleMeshGeometry.h"
#include "geometry/PxHeightFieldGeometry.h"
#include "ConvexCoreShape.h"
#include "SceneDynamics.h"
#include "NpPBDParticleSystem.h"
#include "NpScene.h"
#include "ScGpuActorSim.h"
#include "ScShapeInteraction.h"
#include "PxsSimpleIslandManager.h"
#include "PxsContactManager.h"
#include "PxsRigidBody.h"
#include "PxsContext.h"
#include "BpAABBManagerBase.h"

namespace physx { namespace vk {
namespace {
bool reserve(Context& ctx,Buffer& b,PxU64 bytes,bool host=false)
{
    if(bytes>ctx.properties.limits.maxStorageBufferRange) return false;
    if(b.handle && b.size>=bytes) return true;
    Buffer next;
    if(!next.create(ctx,bytes,host)) return false;
    b.destroy(ctx.device);
    b=next;
    return true;
}
}

// A real scene element owns the filter-pair ID, overlap lifetime and
// particle edge in the same island graph as the rigid actors.
class ParticleVolume final : public Sc::GPUActorSim
{
    NpPBDParticleSystem& actor;
    Buffer shapes,deviceShapes,contacts,spray,rows,history;
    bool publishedSelfCollision=false;
    VkDeviceSize uploadBytes=0;
    ParticlePrimitiveBatch primary={},diffuse={};
    ParticleConstraintBatch constraints={};
public:
    bool hasCores=false,direct=false;
    // The first successful mixed step makes sorted arrays and neighbor
    // indices observable. Reserve the next rollback copy without reading
    // or publishing any state. Large or mutable systems still grow on use.
    bool primeHistory(const PxVulkanParticleSystemViews& v,bool disabled)
    {
        const PxU64 bytes=4ull*v.nbParticles*(12ull+(disabled?0:v.maxNeighborhood));
        return !bytes || bytes>1024*1024 || reserve(actor.vulkan().bindings.context(),history,bytes);
    }
    PxArray<ParticlePrimitive> candidates;
    PxArray<ParticleHull> instances;
    ConvexHulls hulls;
    struct Surface { PxRefCounted* mesh; ParticleHull instance; };
    PxArray<Surface> surfaces;
    PxArray<ParticleHull> fields;
    explicit ParticleVolume(Sc::Scene& scene,NpPBDParticleSystem& owner)
        :GPUActorSim(scene,owner.getCore(),&owner.getCore().getShapeCore()),actor(owner)
    {
        auto& islands=*scene.getSimpleIslandManager();
        mNodeIndex=islands.addNode(false,false,IG::Node::ePARTICLESYSTEM_TYPE,this);
        islands.activateNode(mNodeIndex);
    }
    ~ParticleVolume() override
    {
        destroyLowLevelVolume();
        getScene().getSimpleIslandManager()->removeNode(mNodeIndex);
        mCore.setSim(nullptr);
        const auto device=actor.vulkan().bindings.context().device;
        shapes.destroy(device);
        deviceShapes.destroy(device);
        contacts.destroy(device);
        spray.destroy(device);
        rows.destroy(device);
        history.destroy(device);
    }
    PxActor* getPxActor() const override { return &actor; }

    // FEM can reject *after* running constraints. Keep only live,
    // observable ranges that the submitted solve can overwrite. Other
    // channels are banked or retired at growth. onBegin can register
    // between the rejection and retry.
    bool preserve(VkCommandBuffer cmd,PxVulkanParticleSystemViews& old,const PxVulkanParticleSystemViews& next)
    {
        if(!old.hasState || !old.nbParticles || !next.nbParticleBuffers) return true;
        const bool sorted=old.sortedVelocity.buffer==next.sortedVelocity.buffer;
        const bool neighbors=old.neighborCount.buffer==next.neighborCount.buffer;
        if(!sorted && !neighbors) return true;
        const bool indices=neighbors && publishedSelfCollision;
        const PxU64 words=(sorted?11ull:0)+(neighbors?1ull:0)+(indices?old.maxNeighborhood:0);
        const PxU64 bytes=4*words*old.nbParticles;
        if(!reserve(actor.vulkan().bindings.context(),history,bytes)) return false;
        VkDeviceSize offset=0;
        auto save=[&](PxVulkanParticleRange& range) {
            const VkBufferCopy region={range.offset,offset,range.bytes};
            vkCmdCopyBuffer(cmd,range.buffer,history.handle,1,&region);
            range={history.handle,offset,range.bytes};
            offset+=range.bytes;
        };
        if(sorted)
        {
            save(old.sortedPositionInvMass);
            save(old.sortedVelocity);
            save(old.sortedPhase);
            save(old.unsortedToSorted);
            save(old.sortedToUnsorted);
        }
        if(neighbors) save(old.neighborCount);
        if(indices) save(old.neighborIndices);
        return offset==bytes;
    }
    void published(bool keep,bool disabled)
    {
        publishedSelfCollision=!disabled;
        if(history.handle && !keep) history.destroy(actor.vulkan().bindings.context().device);
    }
    bool update(const PxU32* leaf)
    {
        uploadBytes=0;
        hasCores=false;
        candidates.clear();
        instances.clear();
        hulls.clear();
        surfaces.clear();
        fields.clear();
        if(!leaf || !leaf[15] || actor.getCore().getFlags()&PxParticleFlag::eDISABLE_RIGID_COLLISION)
        {
            destroyLowLevelVolume();
            return true;
        }
        PxBounds3 bounds;
        PxMemCopy(&bounds,leaf+8,sizeof(bounds));
        if(!bounds.isValid() || bounds.isEmpty()) return false;
        const PxU32 id=mShapeSim.getElementID();
        auto& scene=getScene();
        scene.getBoundsArray().setBounds(bounds,id);
        if(!mShapeSim.isInBroadPhase())
        {
            if(!scene.getLowLevelContext()->getTransformCache().initEntry(id)) return false;
            addToAABBMgr(Bp::FilterType::PARTICLESYSTEM);
            if(!mShapeSim.isInBroadPhase()) return false;
            scene.getLowLevelContext()->getTransformCache().setTransformCache(PxTransform(PxIdentity),0,id);
        }
        else
        {
            scene.updateContactDistance(id,mShapeSim.getContactOffset());
            scene.getAABBManager()->getChangedAABBMgActorHandleMap().growAndSet(id);
        }
        return true;
    }
    void upload(VkCommandBuffer cmd) const
    {
        if(!uploadBytes) return;
        const VkBufferCopy region={0,0,uploadBytes};
        vkCmdCopyBuffer(cmd,shapes.handle,deviceShapes.handle,1,&region);
    }
    bool bind(const Buffer& table,PxU32 nodes,PxU32 slots,PxU32 capacity,const SceneMeshes& cache,const SceneSDF& sdf,PxU32 links)
    {
        const PxU32 count=candidates.size();
        if(!count) return true;
        auto& state=actor.vulkan();
        auto& ctx=state.bindings.context();
        auto& step=state.step;
        const PxU32 live=state.current.nbParticles;
        const PxU32 nm=surfaces.size(),nf=fields.size();
        const PxU64 perParticle=PxU64(count)+5ull*nm;
        const PxU32 limit=PxU32(PxMin(PxU64(capacity),perParticle*live));
        const PxU32 nh=instances.size(),records=hulls.size();
        const PxU64 bytes=ParticlePrimitiveBatch::shapeBytes(count,nh,records,nm+nf)+
                          ParticlePrimitiveBatch::sceneBytes(count);
        const PxU64 inputBytes=bytes-128ull*nh*sizeof(PxVec4);
        // Allow one additional overlapping primitive on small systems.
        // Only backing allocations grow. Both logical limits stay exact.
        const bool headroom=direct && !shapes.handle && !nh && !nm && !nf && count<=32 && live<=512;
        const PxU32 storage=headroom ? PxMin(capacity,limit+live) : limit;
        const PxU64 shapeStorage=headroom ? inputBytes+sizeof(ParticlePrimitive)+2*sizeof(PxVec4) : inputBytes;
        if(!reserve(ctx,shapes,shapeStorage,true) || (nh && !reserve(ctx,deviceShapes,bytes)) ||
           !reserve(ctx,contacts,4*ParticlePrimitives::words(live,storage,nf)) ||
           !reserve(ctx,rows,4*ParticleConstraintBatch::words(storage,slots))) return false;
        auto* dst=static_cast<ParticlePrimitive*>(shapes.mapped);
        PxMemCopy(dst,candidates.begin(),sizeof(*dst)*count);
        if(nh || nm || nf)
        {
            auto* descriptors=reinterpret_cast<ParticleHull*>(dst+count);
            if(nh) PxMemCopy(descriptors,instances.begin(),sizeof(*descriptors)*nh);
            // Broad-phase reinsertion can reverse the order of existing
            // terrain shapes. Preserve the per-particle contact budget and
            // summation order by geometry pass, then by stable element ID.
            if(nm>1) PxSort(surfaces.begin(),nm,[&](const Surface& x,const Surface& y) {
                const auto& a=candidates[x.instance.shapeIndex];
                const auto& b=candidates[y.instance.shapeIndex];
                return a.type()!=b.type()?a.type()<b.type():a.shape<b.shape;
            });
            PxU32 slot=0;
            for(PxU32 m=0;m<nm;++m)
            {
                ParticleHull instance=surfaces[m].instance;
                instance.offset=cache.base(surfaces[m].mesh);
                if(instance.offset>=cache.size()) return false;
                if(nm>1)
                {
                    // Leave the primitive and SDF slots untouched. Both
                    // directions of the surface descriptor map must agree.
                    while(slot<count && candidates[slot].type()!=PxGeometryType::eTRIANGLEMESH &&
                          candidates[slot].type()!=PxGeometryType::eHEIGHTFIELD) ++slot;
                    if(slot==count) return false;
                    dst[slot]=candidates[instance.shapeIndex];
                    dst[slot].linkData=m;
                    instance.shapeIndex=slot++;
                }
                descriptors[nh+m]=instance;
            }
            if(nf) PxMemCopy(descriptors+nh+nm,fields.begin(),sizeof(*descriptors)*nf);
            if(nh)
            {
                hulls.copyTo(descriptors+nh+nm+nf);
                uploadBytes=inputBytes;
            }
        }
        auto* ranges=reinterpret_cast<PxVec4*>(static_cast<PxU8*>(shapes.mapped)+inputBytes-
                                               ParticlePrimitiveBatch::sceneBytes(count));
        const auto& boxes=getScene().getBoundsArray();
        for(PxU32 i=0;i<=count;++i)
        {
            const auto& box=boxes.getBounds(i?dst[i-1].shape:mShapeSim.getElementID());
            ranges[2*i]=PxVec4(box.minimum,0);
            ranges[2*i+1]=PxVec4(box.maximum,0);
        }
        const auto& grid=step.grid;
        ranges[0].w=grid.cell;
        const PxU32 dimensions[]={grid.x,grid.y,grid.z,0};
        PxMemCopy(ranges+2*(count+1),dimensions,sizeof(dimensions));
        const auto& packet=nh?deviceShapes:shapes;
        primary={packet,count,contacts,limit,nh,records,hasCores,nm?&cache.buffer():nullptr,nm,nm?cache.size():0u,
                 nf?&sdf.fields():nullptr,nf,nf?sdf.fieldSlots():0u,true};
        constraints={table,rows,nodes,slots,links};
        step.primitives=&primary;
        step.constraints=&constraints;
        const PxU32 extra=state.current.maxDiffuseParticles;
        if(extra)
        {
            const PxU32 d=PxU32(PxMin(PxU64(capacity),perParticle*extra));
            if(!reserve(ctx,spray,4*ParticlePrimitives::words(extra,d,nf))) return false;
            diffuse=primary;
            diffuse.contacts=spray;
            diffuse.limit=d;
            step.diffusePrimitives=&diffuse;
        }
        return true;
    }
};

bool addParticleVolume(Sc::Scene& scene,PxPBDParticleSystem& user)
{
    auto& actor=static_cast<NpPBDParticleSystem&>(user);
    actor.vulkan().volume=PX_NEW(ParticleVolume)(scene,actor);
    return actor.vulkan().volume!=nullptr;
}

void detachVolume(PxPBDParticleSystem& user)
{
    auto& actor=static_cast<NpPBDParticleSystem&>(user);
    PX_DELETE(actor.vulkan().volume);
    actor.vulkan().volume=nullptr;
}

bool SceneParticles::collect(const PxsContactManager& cm,PxsContext& ll,bool newPair)
{
    const auto& unit=cm.getWorkUnit();
    // CUDA excludes modifiable pairs from its particle narrow phase.
    // They publish neither particle constraints nor modifiable patches.
    using F=PxcNpWorkUnitFlag;
    if(!(unit.mFlags&F::eDETECT_DISCRETE_CONTACT) || (unit.mFlags&F::eMODIFIABLE_CONTACT)) return true;
    auto* pair=cm.getShapeInteraction();
    if(!pair) return false;
    const bool first=pair->getActor0().isParticleSystem()!=0;
    auto& volume=static_cast<ParticleVolume&>(first?pair->getActor0():pair->getActor1());
    auto& shape=first?pair->getShape1():pair->getShape0();
    auto& owner=shape.getActor();
    if(!predicted) return false;
    const bool link=owner.getActorType()==PxActorType::eARTICULATION_LINK;
    const PxU32 identity=link?owner.getNodeIndex().linkData():0;
    if(link && !(identity&1)) return false;
    hasLinks|=link;
    const auto& g=shape.getCore().getGeometry();
    PxVec3 size(0);
    PxU32 tag=identity,geometry=PxU32(g.getType());
    switch(g.getType())
    {
        case PxGeometryType::eCONVEXCORE:
        {
            const auto& core=static_cast<const PxConvexCoreGeometry&>(g);
            if(!coreDimensions(core,size)) return false;
            // The scene AABB already includes the margin. CUDA tests particle
            // separation against the uninflated support in particleCollision.cuh.
            volume.hasCores=true;
            geometry=ParticlePrimitive::coreBase+PxU32(core.getCoreType());
            break;
        }
        case PxGeometryType::eHEIGHTFIELD:
        {
            static_assert(PxGeometryType::eHEIGHTFIELD==9,"particle heightfield layout");
            const auto& gfield=static_cast<const PxHeightFieldGeometry&>(g);
            if(!gfield.isValid() || !cache.collect(gfield.heightField)) return false;
            auto& list=volume.surfaces;
            tag=list.size();
            if(tag==list.capacity() && (tag>PX_MAX_U32/2 || !list.reserve(PxMax(8u,tag*2)))) return false;
            list.pushBack(ParticleVolume::Surface{gfield.heightField,
                {PxVec4(0,0,0,1),volume.candidates.size(),0,identity,0}});
            size=PxVec3(gfield.rowScale,gfield.heightScale,gfield.columnScale);
            break;
        }
        case PxGeometryType::eTRIANGLEMESH:
        {
            static_assert(PxGeometryType::eTRIANGLEMESH==8,"particle surface layout");
            const auto& mesh=static_cast<const PxTriangleMeshGeometry&>(g);
            if(!mesh.isValid()) return false;
            if(mesh.triangleMesh->getSDF())
            {
                const PxU32 slot=sdf.indexOf(shape.getCore());
                auto& list=volume.fields;
                tag=list.size();
                if(slot==PX_MAX_U32 || (tag==list.capacity() &&
                   (tag>PX_MAX_U32/2 || !list.reserve(PxMax(8u,tag*2))))) return false;
                const auto& q=mesh.scale.rotation;
                list.pushBack(ParticleHull{PxVec4(q.x,q.y,q.z,q.w),volume.candidates.size(),slot,identity,0});
                geometry=ParticlePrimitive::sdfMesh;
                size=mesh.scale.scale;
                needsAtlas=true;
                break;
            }
            if(!cache.collect(mesh.triangleMesh)) return false;
            auto& list=volume.surfaces;
            tag=list.size();
            if(tag==list.capacity() && (tag>PX_MAX_U32/2 || !list.reserve(PxMax(8u,tag*2)))) return false;
            const auto& q=mesh.scale.rotation;
            list.pushBack(ParticleVolume::Surface{mesh.triangleMesh,
                {PxVec4(q.x,q.y,q.z,q.w),volume.candidates.size(),0,identity,0}});
            size=mesh.scale.scale;
            break;
        }
        case PxGeometryType::eCONVEXMESH:
        {
            const auto& mesh=static_cast<const PxConvexMeshGeometry&>(g);
            auto& instances=volume.instances;
            PxU32 offset;
            if(!volume.hulls.collect(mesh) || !volume.hulls.lookup(mesh.convexMesh,offset)) return false;
            tag=instances.size();
            if(tag==instances.capacity() && (tag>PX_MAX_U32/2 || !instances.reserve(PxMax(8u,tag*2)))) return false;
            const auto& q=mesh.scale.rotation;
            instances.pushBack(ParticleHull{PxVec4(q.x,q.y,q.z,q.w),volume.candidates.size(),offset,identity,0});
            size=mesh.scale.scale;
            break;
        }
        case PxGeometryType::ePLANE: break;
        case PxGeometryType::eSPHERE: size.x=static_cast<const PxSphereGeometry&>(g).radius; break;
        case PxGeometryType::eBOX: size=static_cast<const PxBoxGeometry&>(g).halfExtents; break;
        case PxGeometryType::eCAPSULE:
        {
            auto& c=static_cast<const PxCapsuleGeometry&>(g);
            size=PxVec3(c.halfHeight,c.radius,0);
            break;
        }
        default: return false;
    }
    const PxU32 id=shape.getElementID();
    const PxTransform& pose=ll.getTransformCache().getTransformCache(id).transform;
    auto& list=volume.candidates;
    if(list.size()==list.capacity() &&
       (list.size()>PX_MAX_U32/2 || !list.reserve(PxMax(8u,2*list.size())))) return false;
    // Keep the original pass through any mesh reordering. Neither the
    // element ID nor the contact manager mapping is modified.
    if(newPair) geometry|=ParticlePrimitive::newPair;
    list.pushBack(ParticlePrimitive{PxVec4(pose.p,shape.getContactOffset()),PxVec4(pose.q.x,pose.q.y,pose.q.z,pose.q.w),
        PxVec4(size,shape.getRestOffset()),geometry,id,owner.isStaticRigid()?PX_MAX_U32:owner.getNodeIndex().index(),tag});
    contacts=true;
    return true;
}

namespace {
bool reject(const char* reason)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Vulkan particle simulation rejected: %s.",reason);
    return false;
}
}

bool SceneParticles::capture(NpScene& scene,PxPBDParticleSystem* const* list,PxU32 count,bool rigid)
{
    cancel();
    systems.clear();
    contacts=needsPrediction=needsAtlas=hasLinks=false;
    mixed=count && (scene.getNbDeformableSurfaces() || scene.getNbDeformableVolumes());
    positions=velocities=0;
    if(!systems.reserve(count)) return reject("cannot allocate the system list");
    for(PxU32 i=0;i<count;++i)
    {
        auto& actor=*static_cast<NpPBDParticleSystem*>(list[i]);
        auto& state=actor.vulkan();
        const auto& core=actor.getCore();
        const auto& data=core.getShapeCore().getLLCore();
        if(data.mCallback) return reject("CUDA particle callbacks require Vulkan interop");
        if(!state.volume) return reject("missing scene volume");
        state.volume->direct=scene.getFlags().isSet(PxSceneFlag::eENABLE_DIRECT_GPU_API);
        if(state.bindings.size() && (mixed || (rigid && !(data.mFlags&PxParticleFlag::eDISABLE_RIGID_COLLISION))))
            needsPrediction=true;
        else if(!state.volume->update(nullptr)) return false;
        positions=PxMax(positions,PxU32(data.solverIterationCounts)&255u);
        velocities=PxMax(velocities,PxU32(data.solverIterationCounts)>>8);
        if(!state.bindings.size() && !state.callback && !state.previous.hasState) continue;
        auto& view=state.current;
        view={};
        view.system=&actor;
        view.gpuIndex=state.gpuIndex;
        view.context=&state.bindings.context();
        view.nbParticleBuffers=state.bindings.size();
        auto& step=state.step;
        step={};
        if(!state.bindings.sceneCapacity(step.grid.capacity,&view.nbParticles,&view.maxDiffuseParticles))
            return reject("invalid total capacity");
        if(view.nbParticleBuffers && !state.materials.snapshot(scene,state.bindings.context(),step))
            return reject("missing particle material or phase");
        step.shapeRestOffset=core.getRestOffset();
        step.fullAdvection=data.mFlags&PxParticleFlag::eFULL_DIFFUSE_ADVECTION;
        auto& p=state.params;
        p.potentials=view.maxDiffuseParticles!=0;
        p.x=data.gridSizeX;
        p.y=data.gridSizeY;
        p.z=data.gridSizeZ;
        p.contact=data.particleContactOffset;
        p.shapeContactDistance=core.getContactOffset();
        p.solid=data.solidRestOffset;
        p.rest=data.fluidRestOffset;
        p.neighborhoodScale=data.mNeighborhoodScale;
        p.maxNeighbors=data.mMaxNeighborhood;
        p.maxVelocity=data.maxVelocity;
        p.boundaryScale=data.fluidBoundaryDensityScale;
        p.locks=PxU32(data.mLockFlags);
        p.disableSelfCollision=data.mFlags&PxParticleFlag::eDISABLE_SELF_COLLISION;
        p.speculative=data.mFlags&PxParticleFlag::eENABLE_SPECULATIVE_CCD;
        systems.pushBack(&state);
    }
    mixed=mixed && !systems.empty();
    keepHistory=mixed;
    if(mixed)
    {
        needsPrediction=true;
        // A lone non-self-colliding surface without rigid actors can
        // emit at most one contact per (triangle, live particle). Skip
        // the backup when even this upper bound fits the scene budget.
        PxDeformableSurface* surface=nullptr;
        if(!rigid && !scene.getNbDeformableVolumes() && scene.getNbDeformableSurfaces()==1 &&
           scene.getDeformableSurfaces(&surface,1)==1 &&
           surface->getDeformableBodyFlags().isSet(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION))
        {
            const auto& g=static_cast<const PxTriangleMeshGeometry&>(surface->getShape()->getGeometry());
            const PxU32 faces=g.triangleMesh->getNbTriangles();
            PxU64 live=0;
            for(auto* s:systems) live+=s->current.nbParticles;
            keepHistory=faces && live>scene.getGpuDynamicsConfig().maxDeformableSurfaceContacts/faces;
        }
    }
    return true;
}

bool SceneParticles::configure(const Buffer& status,const PxVec3& gravity,
                         float dt,bool tgs,bool substeps)
{
    entries.clear();
    if(!entries.reserve(systems.size())) return false;
    bool callbacks=false;
    for(auto* s:systems) if(s->callback) callbacks=true;
    for(auto* s:systems)
    {
        auto& step=s->step;
        step.grid.gx=gravity.x;
        step.grid.gy=gravity.y;
        step.grid.gz=gravity.z;
        if(!s->calibration.configure(step,s->params,dt,positions,velocities,tgs,substeps)) return false;
        auto& v=s->current;
        v.status=status.handle;
        v.neighborStride=v.nbParticles;
        v.maxParticles=step.grid.capacity;
        v.maxNeighborhood=step.maxNeighbors;
        v.gridSizeX=step.grid.x;
        v.gridSizeY=step.grid.y;
        v.gridSizeZ=step.grid.z;
        v.gridCellWidth=step.grid.cell;
        v.particleContactOffset=s->params.contact;
        v.particleContactDistance=step.fluid.radius;
        v.particleContactDistanceInv=1.f/step.fluid.radius;
        v.particleContactDistanceSq=step.fluid.radius*step.fluid.radius;
        v.solidRestOffset=s->params.solid;
        v.fluidRestOffset=s->params.rest;
        v.nbGroups=step.grid.groups;
        v.nbMaterials=step.grid.materials;
        v.materialStride=step.grid.materialStride;
        step.views=&v;
        step.callback=s->callback;
        step.reportConstraints=callbacks;
        if(!v.nbParticleBuffers) continue;
        entries.pushBack(ParticleBatch::Entry{s->bindings,step,entries.size()});
    }
    return true;
}

bool SceneParticles::begin(ComputePass& owner,const Buffer& status)
{
    if(!owner.begin()) return false;
    vkCmdFillBuffer(owner.cmd,status.handle,0,4,0);
    // onBegin runs before gathering its own buffers. Earlier systems
    // have already established their new offsets in the CUDA loop.
    const bool callbacks=!systems.empty() && systems[0]->step.reportConstraints;
    if(callbacks) for(auto* s:systems)
    {
        auto& b=s->bindings;
        const auto* old=b.changed && s->previous.hasState?b.simulation.committed():nullptr;
        for(PxU32 i=0;i<b.size();++i)
        {
            auto& link=b.at(i);
            const PxU32 start=link.start.load(std::memory_order_relaxed);
            link.callbackStart=old?old->offsetById(link.buffer->getUniqueId(),start):start;
        }
    }
    for(auto* s:systems)
    {
        auto& sim=s->bindings.simulation;
        sim.beginInput=false;
        if(!sim.valid && s->volume->direct && s->current.nbParticles && s->current.maxParticles<=4096 &&
           !s->callback && !s->current.maxDiffuseParticles)
        {
            // Flat state, metadata and predicted bounds use alternating
            // banks. No previous generation exists at this point.
            const auto& v=s->current;
            const PxU64 n=v.maxParticles;
            const PxU32 other=sim.next^1;
            if(!sim.ensure(sim.state[other],16*n) ||
               !sim.ensure(sim.metadata[other],1+n+v.nbGroups+PxU64(v.nbMaterials)*v.materialStride) ||
               !sim.ensure(sim.volumes[other],ParticleBounds::words(v.maxParticles,0)) ||
               (keepHistory && !s->volume->primeHistory(v,s->params.disableSelfCollision))) return false;
        }
        // Preserve the last published order and neighborhood through
        // a rejected preflight, even if a callback registers only later.
        sim.deferOrder=needsPrediction;
        if(!callbacks) continue;
        if(s->callback)
        {
            auto before=s->previous.hasState?s->previous:s->current;
            before.status=status.handle;
            if(before.hasState && before.nbParticles)
            {
                // onBegin can write these two channels. Gather from a compact
                // temporary, never from a modified committed generation.
                const PxU64 n=before.nbParticles;
                if(!sim.ensure(sim.work,PxMax(8*n,4+27ull*s->current.maxParticles))) return false;
                const VkBufferCopy regions[]={{before.positionInvMass.offset,0,16*n},
                                              {before.velocity.offset,16*n,16*n}};
                vkCmdCopyBuffer(owner.cmd,before.velocity.buffer,sim.work.handle,2,regions);
                before.positionInvMass={sim.work.handle,0,16*n};
                before.velocity={sim.work.handle,16*n,16*n};
                sim.beginInput=true;
            }
            if(!recordParticleEvent(owner.cmd,*s->callback,&PxVulkanParticleSystemCallback::onBegin,
                                    before)) return false;
        }
        PxU32 start=0;
        auto& b=s->bindings;
        for(PxU32 i=0;i<b.size();++i)
        {
            auto& link=b.at(i);
            link.callbackStart=start;
            start+=link.buffer->getNbActiveParticles();
        }
    }
    return true;
}

bool SceneParticles::predict(ComputePass& owner,const Buffer& leaves,const Buffer& status,const PxVec3& gravity,
                             float dt,bool tgs,bool substeps,SceneSurfaces* surface)
{
    if(!configure(status,gravity,dt,tgs,substeps) || !begin(owner,status)) return false;
    if(surface && !surface->recordSweep(owner.cmd)) return false;
    predicted=true;
    for(const auto& entry:entries)
    {
        ParticleBounds::Leaf leaf={leaves,status,entry.leaf};
        if(!entry.system.prepare(owner.cmd,entry.step,&leaf)) return false;
        entry.system.predicted=true;
    }
    PxArray<PxVulkanParticleSystemViews> saved;
    if(keepHistory)
    {
        if(!saved.reserve(systems.size())) return false;
        for(auto* s:systems)
        {
            saved.pushBack(s->previous);
            if(!s->volume->preserve(owner.cmd,saved.back(),s->current)) return false;
        }
    }
    particleEventBarrier(owner.cmd);
    if(!owner.finish() || (surface && !surface->finishSweep()) || *static_cast<const PxU32*>(status.mapped)) return false;
    for(PxU32 i=0;i<saved.size();++i) systems[i]->previous=saved[i];
    const auto* words=static_cast<const PxU32*>(leaves.mapped);
    for(auto* s:systems)
    {
        if(!s->current.nbParticleBuffers) continue;
        if(!s->volume->update(words)) return false;
        words+=16;
    }
    return true;
}

bool SceneParticles::bind(PxU32 nodes,PxU32 slots,const IG::IslandSim* sim,PxU32 links)
{
    if(!contacts) return true;
    if(links>PX_MAX_U32-slots) return false;
    const PxU64 bytes=4*ParticleConstraintBatch::bodyWords(nodes,slots+links,links);
    Buffer& input=sim && !links?prescribed:table;
    const PxU64 prefix=4*ParticleConstraintBatch::bodyWords(nodes,slots,0);
    if(!reserve(ctx,input,bytes,sim && !links) || (sim && links && !reserve(ctx,prescribed,prefix,true))) return false;
    if(sim)
    {
        // With no dynamic bodies there is no rigid iteration pass. Supply
        // the same prescribed inputs as TgsFrame, including slot zero.
        auto* data=static_cast<PxU32*>(prescribed.mapped);
        PxMemZero(data,size_t(prefix));
        for(PxU32 i=1;i<slots;++i)
        {
            const auto id=sim->getActiveKinematics()[i-1];
            if(id.index()>=nodes || !sim->getNode(id).isKinematic()) return false;
            const auto& core=static_cast<PxsRigidBody*>(sim->getObject(id,IG::Node::eRIGID_BODY_TYPE))->getCore();
            const PxU32 entry[]={i,1,PX_MAX_U32,0};
            PxMemCopy(data+4*id.index(),entry,sizeof(entry));
            auto* body=data+4*nodes+32*i;
            PxMemCopy(body,&core.body2World.p,sizeof(PxVec3));
            body[7]=core.lockFlags;
            PxMemCopy(body+16,&core.linearVelocity,sizeof(PxVec3));
            PxMemCopy(body+20,&core.angularVelocity,sizeof(PxVec3));
        }
    }
    for(auto* s:systems)
        if(!s->volume->bind(input,nodes,slots+links,limit,cache,sdf,links)) return false;
    return true;
}

bool SceneParticles::post(VkCommandBuffer cmd)
{
    for(auto* s:systems)
    {
        s->current.hasState=true;
        if(s->callback && !recordParticleEvent(cmd,*s->callback,&PxVulkanParticleSystemCallback::onPostSolve,s->current))
            return false;
    }
    particleEventBarrier(cmd);
    return true;
}

void SceneParticles::cancel()
{
    PxU32 ignored;
    if(inFlight) island.complete(false,ignored);
    if(batch.target) batch.complete(false,ignored);
    stream=nullptr;
    fem.clear();
    if(predicted)
        for(auto* s:systems) if(s->bindings.pending) s->bindings.complete(false,ignored);
    predicted=inFlight=false;
}

// Without a TgsFrame, supply the prescribed slots including slot zero
// before the link setup appends its spatial responses.
void SceneParticles::uploadPrescribed(VkCommandBuffer cmd,PxU32 nodes,PxU32 slots,PxU32 links)
{
    const VkBufferCopy prefix={0,0,4*ParticleConstraintBatch::bodyWords(nodes,slots,0)};
    const PxU64 bytes=4*ParticleConstraintBatch::bodyWords(nodes,slots+links,links);
    vkCmdCopyBuffer(cmd,prescribed.handle,table.handle,1,&prefix);
    vkCmdFillBuffer(cmd,table.handle,prefix.size,bytes-prefix.size,0);
}

bool SceneParticles::couple(TgsBodies& owner,const Buffer& leaves,const Buffer& status,const PxVec3& gravity,
                            float dt,bool tgs,bool substeps,PxU32 nodes,PxU32 slots,SceneArticulations& scene,
                            const IG::IslandSim* standalone,bool friction)
{
    const PxU32 links=hasLinks?scene.linkCount():0;
    if(!predicted || (hasLinks && !links) || !bind(nodes,slots,standalone,links) || !configure(status,gravity,dt,tgs,substeps)) return false;
    for(auto* s:systems) s->volume->upload(owner.cmd);
    if(standalone) uploadPrescribed(owner.cmd,nodes,slots,links);
    if(!island.record(owner,leaves,entries.begin(),entries.size(),positions,velocities,substeps,
                      scene.iterations(),hasLinks?&scene:nullptr,standalone?&status:nullptr)) return false;
    inFlight=true;
    if(standalone && !scene.recordStandalone(owner.cmd,positions,velocities,friction,&island)) return false;
    return hasLinks || post(owner.cmd);
}

bool SceneParticles::beginFem(TgsBodies& owner,const Buffer& leaves,const Buffer& status,const Buffer& readback,const PxVec3& gravity,
                              float dt,bool tgs,bool substeps,PxU32 nodes,PxU32 slots,const IG::IslandSim* sim,
                              SceneArticulations* scene)
{
    const PxU32 links=hasLinks && scene?scene->linkCount():0;
    if(stream || !readback.mapped || readback.size<4 || (hasLinks && !links) || !bind(nodes,slots,sim,links) ||
       !configure(status,gravity,dt,tgs,substeps)) return false;
    stream=&owner;
    // The rigid solver publishes the status word to a separate host buffer.
    // Standalone particles use the same coherent allocation for both roles.
    femStatus=&readback;
    femLeaves=&leaves;
    prescribedLeader=nullptr;
    if(entries.empty()) return true;
    if(!predicted || !fem.reserve(entries.size())) return false;
    const auto cmd=owner.cmd;
    if(contacts) for(auto* s:systems) s->volume->upload(cmd);
    if(contacts && (!sim || links))
    {
        if(sim) uploadPrescribed(cmd,nodes,slots,links);
        // Let the outer FEM pass drive the rigid island. ParticleIsland
        // still owns the shared rigid snapshot and velocity reductions.
        if(!island.record(owner,leaves,entries.begin(),entries.size(),positions,velocities,substeps,
                          links?scene->iterations():nullptr,links?scene:nullptr,sim?&status:nullptr,true)) return false;
        inFlight=true;
    }
    else
    {
        PxArray<PxU32> coupled;
        if(!batch.prepareEntries(cmd,ctx,leaves,entries.size(),status,entries.begin(),entries.size(),coupled)) return false;
        if(!coupled.empty())
        {
            prescribedLeader=&entries[coupled[0]].system.simulation;
            if(!prescribedLeader->stageBodies(cmd)) return false;
        }
        for(auto& entry:entries)
        {
            auto& s=entry.system.simulation;
            if(!s.beginConstraints(cmd,entry.step.constraints?&prescribedLeader->rigid:nullptr,false)) return false;
        }
    }
    for(auto& entry:entries)
    {
        auto& s=entry.system.simulation;
        auto* actor=static_cast<NpPBDParticleSystem*>(entry.step.views->system);
        // Match ParticleVolume::update, including when this flag was set
        // before insertion. Keep the system's self solve and callbacks.
        if(actor->getCore().getFlags()&PxParticleFlag::eDISABLE_RIGID_COLLISION) continue;
        fem.pushBack(ParticleFem{actor,&entry.step,
            &s.ordered,&s.state[s.next],&s.metadata[s.next],&s.fluid,&s.work,s.transfers[s.next].count()});
    }
    particleEventBarrier(cmd);
    return true;
}

bool SceneParticles::projectFem(PxU32 iteration,bool stageLinks)
{
    if(inFlight) return island.iterate(iteration,stageLinks);
    if(prescribedLeader) prescribedLeader->resetBodySums(stream->cmd);
    for(auto& entry:entries)
        if(!entry.system.simulation.iterateConstraints(stream->cmd,iteration,true)) return false;
    return true;
}

void SceneParticles::applyFem()
{
    for(auto& entry:entries) entry.system.simulation.applyConstraints(stream->cmd);
}

bool SceneParticles::finishFem()
{
    if(inFlight) return island.finishIterations();
    for(auto& entry:entries) if(!entry.system.simulation.endConstraints(stream->cmd)) return false;
    for(auto& entry:entries) if(!entry.system.simulation.advance(stream->cmd)) return false;
    for(auto& entry:entries) if(!entry.system.simulation.integrate(stream->cmd)) return false;
    return true;
}

bool SceneParticles::validateFem(PxU32& error) const
{
    error=*static_cast<const PxU32*>(femStatus->mapped);
    return !error;
}

bool SceneParticles::publishFem()
{
    for(auto& entry:entries) if(!entry.system.publish(stream->cmd)) return false;
    return post(stream->cmd);
}

bool SceneParticles::completeFem(PxU32& error)
{
    stream=nullptr;
    fem.clear();
    return complete(true,*femLeaves,error);
}

bool SceneParticles::publishLinks(VkCommandBuffer cmd)
{
    if(!inFlight || !hasLinks) return false;
    if(!mixed) return island.publish() && post(cmd);
    // Merge the tree error now. A mixed frame publishes particle views
    // and fires callbacks once, after FEM reports pass validation.
    island.linkDispatch(3);
    return true;
}

bool SceneParticles::complete(bool submitted,const Buffer& leaves,PxU32& error)
{
    const bool accepted=inFlight ? island.complete(submitted,error) :
        entries.size()?batch.complete(submitted,error):submitted;
    predicted=inFlight=false;
    if(!accepted)
    {
        // A failed solve submission invalidates the scene. Its scratch
        // may already have replaced the last published state.
        if(submitted) for(auto* s:systems) s->previous={};
        return false;
    }
#if PX_ENABLE_SIM_STATS
    PxU64 total=0;
    for(const auto& entry:entries)
    {
        const auto& sim=entry.system.simulation;
        if(sim.prepared.views && sim.prepared.primitives)
            total+=static_cast<const PxU32*>(sim.readback.mapped)[2];
    }
    peakContacts=PxMax(peakContacts,PxU32(PxMin<PxU64>(total,PX_MAX_U32)));
#endif
    // Only the published shape bounds cross the host boundary for PxActor.
    const auto* words=static_cast<const PxU32*>(leaves.mapped);
    for(auto* s:systems)
    {
        s->previous=s->current;
        s->volume->published(keepHistory && s->current.nbParticles,s->params.disableSelfCollision);
        if(!s->callback && !s->current.nbParticleBuffers) s->previous={};
        if(!s->current.nbParticleBuffers)
        {
            s->bounds=PxBounds3::empty();
            continue;
        }
        if(words[15]) PxMemCopy(&s->bounds,words+8,sizeof(PxBounds3));
        else s->bounds=PxBounds3::empty();
        words+=16;
    }
    return true;
}

bool SceneParticles::run(ComputePass& owner,const IG::IslandSim& sim,const Buffer& leaves,const Buffer& status,const PxVec3& gravity,
                         float dt,bool tgs,bool substeps,PxU32& error)
{
    if(hasLinks) return false;
    const PxU32 count=sim.getNbActiveKinematics();
    if(!bind(count?sim.getNbNodes():0,1+count,&sim) || !configure(status,gravity,dt,tgs,substeps)) return false;
    // Independent PGS frame with one private bank. No mixed projection,
    // other consumer, or pre-publication callback can observe a rejected
    // iteration. Resuming after BP also refreshes the iteration settings.
    if(!tgs && !count && !mixed && systems.size()==1 && entries.size()==1)
    {
        auto& step=systems[0]->step;
        step.iterations.transient=step.grid.capacity>=65536 && !step.callback &&
            !step.reportConstraints && !step.fluid.disabled && !step.fluid.potentials;
    }
    if(predicted ? !owner.begin() : !begin(owner,status)) return false;
    if(contacts) for(auto* s:systems) s->volume->upload(owner.cmd);
    if(entries.size() && !batch.recordIndependent(owner.cmd,owner.ctx,leaves,status,entries.begin(),entries.size()))
        return false;
    if(!post(owner.cmd))
    {
        if(entries.size()) batch.complete(false,error);
        return false;
    }
    return complete(owner.finish(),leaves,error);
}
} }
