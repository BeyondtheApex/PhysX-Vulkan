// SPDX-License-Identifier: Apache-2.0
#include "SceneVolumes.h"
#include "ConvexCoreShape.h"
#include "SceneParticles.h"
#include "VolumeParticles.h"
#include "VolumeAnchors.h"
#include "VolumeTetPairs.h"
#include "SurfaceVolumeLinks.h"
#include "NpDeformableSurface.h"
#include "SceneSDF.h"
#include "SceneVolumeContacts.h"
#include "VolumeTree.h"
#include "GuBV32.h"
#include "mesh/GuTriangleMesh.h"
#include "geometry/PxHeightFieldGeometry.h"
#include "NpDeformableVolume.h"
#include "NpScene.h"
#include "NpRigidDynamic.h"
#include "NpArticulationLink.h"
#include "SceneArticulations.h"
#include "NpShape.h"
#include "ScGpuActorSim.h"
#include "ScShapeInteraction.h"
#include "PxsContext.h"
#include "PxsRigidBody.h"
#include "PxsMaterialManager.h"
#include "BpAABBManagerBase.h"
#include "PxsSimpleIslandManager.h"
#include "lowleveldynamics/shared/DyCpuGpuBiasCoefficient.h"
#include "foundation/PxInlineArray.h"
#include <cstring>
#include <initializer_list>
#include "FemFilter.h"

namespace physx { namespace vk {
bool supportsVolumeRigid(const PxGeometry& geometry)
{
    switch(geometry.getType())
    {
        case PxGeometryType::ePLANE:
        case PxGeometryType::eSPHERE:
        case PxGeometryType::eCAPSULE:
        case PxGeometryType::eBOX: return true;
        case PxGeometryType::eCONVEXCORE:
        {
            PxVec3 size;
            return coreDimensions(static_cast<const PxConvexCoreGeometry&>(geometry),size);
        }
        case PxGeometryType::eCONVEXMESH:
            return static_cast<const PxConvexMeshGeometry&>(geometry).convexMesh->isGpuCompatible();
        case PxGeometryType::eTRIANGLEMESH:
        {
            const auto& g=static_cast<const PxTriangleMeshGeometry&>(geometry);
            const auto& m=*static_cast<const Gu::TriangleMesh*>(g.triangleMesh);
            return g.isValid() && (g.triangleMesh->getSDF() || (m.mGRB_BV32Tree && m.mGRB_triIndices && m.mGRB_triAdjacencies && m.mGRB_faceRemap));
        }
        case PxGeometryType::eHEIGHTFIELD:
            return static_cast<const PxHeightFieldGeometry&>(geometry).isValid();
        default: return false;
    }
}

namespace {
using Field=PxDeformableVolumeDataFlag;
bool reject(const char* reason)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Vulkan deformable volume: %s",reason);
    return false;
}
}

// The GPU counter and the API counter have distinct lifetimes. A zero
// transition marks the node ready for island sleep, just as in ScScene.
class VolumeElement final : public Sc::GPUActorSim
{
    NpDeformableVolume& actor;
public:
    VolumeElement(Sc::Scene& scene,NpDeformableVolume& a)
        :GPUActorSim(scene,a.getCore(),&static_cast<NpShape*>(a.getShape())->getCore()),actor(a)
    {
        auto& islands=*scene.getSimpleIslandManager();
        mNodeIndex=islands.addNode(false,false,IG::Node::eDEFORMABLE_VOLUME_TYPE,this);
        islands.activateNode(mNodeIndex);
    }
    ~VolumeElement() override
    {
        destroyLowLevelVolume();
        getScene().getSimpleIslandManager()->removeNode(mNodeIndex);
        mCore.setSim(nullptr);
    }
    PxActor* getPxActor() const override { return &actor; }
    void setActive(bool active)
    {
        auto& islands=*getScene().getSimpleIslandManager();
        if(active) islands.activateNode(mNodeIndex);
        else islands.deactivateNode(mNodeIndex);
    }
    PxU32 index() const { return actor.vulkan().batchIndex; }
    bool update(const PxBounds3& bounds,float distance)
    {
        auto& scene=getScene();
        const PxU32 id=mShapeSim.getElementID();
        scene.getBoundsArray().setBounds(bounds,id);
        if(!mShapeSim.isInBroadPhase())
        {
            if(!scene.getLowLevelContext()->getTransformCache().initEntry(id)) return false;
            addToAABBMgr(Bp::FilterType::DEFORMABLE_VOLUME);
            if(!mShapeSim.isInBroadPhase()) return false;
            scene.getLowLevelContext()->getTransformCache().setTransformCache(PxTransform(PxIdentity),0,id);
        }
        else scene.getAABBManager()->getChangedAABBMgActorHandleMap().growAndSet(id);
        scene.updateContactDistance(id,distance);
        return true;
    }
    void isolate() { destroyLowLevelVolume(); }
    bool restore()
    {
        const auto& state=actor.vulkan();
        return mShapeSim.isInBroadPhase() || update(state.bounds,state.contactDistance);
    }
    bool asleep()
    {
        auto& sim=getScene().getSimpleIslandManager()->getAccurateIslandSim();
        return sim.getActiveNodeIndex(mNodeIndex)==PX_INVALID_NODE;
    }
};

bool VolumeActor::join(Sc::Scene& scene,NpDeformableVolume& actor)
{
    if(element) return false;
    element=PX_NEW(VolumeElement)(scene,actor);
    pending=completed=None;
    wakeDirty=true;
    return element!=nullptr;
}
PxNodeIndex VolumeActor::node() const { return element->getNodeIndex(); }
PxU32 VolumeActor::connect(PxNodeIndex other)
{
    auto& islands=*element->getScene().getSimpleIslandManager();
    auto edge=islands.addContactManager(nullptr,element->getNodeIndex(),other,nullptr,IG::Edge::eSOFT_BODY_CONTACT);
    islands.setEdgeConnected(edge,IG::Edge::eSOFT_BODY_CONTACT);
    return edge;
}
void VolumeActor::disconnect(PxU32 edge)
{
    element->getScene().getSimpleIslandManager()->removeConnection(edge);
}
void VolumeActor::leave()
{
    PX_DELETE(element);
}
void VolumeActor::setWake(float counter)
{
    pending=completed=None;
    wakeDirty=true;
    if(element) element->setActive(counter>0);
}
void VolumeActor::endSimulation()
{
    // PxgSimulationController::updateScBodyAndShapeSim notifies the
    // island manager with the previous list, then builds the new list.
    // The third island pass has already run when the callback fires.
    if(element && pending!=None) element->setActive(pending==Wake);
    pending=completed;
    completed=None;
}
bool VolumeActor::sleeping() const
{
    return !element || element->asleep();
}

struct SceneVolumes::Frame : public PxUserAllocated
{
    NpDeformableVolume& actor;
    VolumeMotion pass;
    VolumePlan plan;
    SceneVolumeStress stress;
    VolumeTree tree;
    SceneVolumeContacts contacts;
    VolumeAnchors anchors;
    Buffer input,upload,state,next,work,report;
    PxInlineArray<VolumePlan::Material,4> cached;
    bool needsUpload=true;
    PxU64 filterRevision=0;
    VolumeTime time={};
    PxU32 mask=0;
    float wake=0;
    bool initialized=false,disableSleep=false;

    explicit Frame(NpDeformableVolume& a):actor(a),pass(a.vulkan().ctx),stress(a.vulkan().ctx),tree(a.vulkan().ctx),
        contacts(a.vulkan().ctx),anchors(a.vulkan().ctx) {}
    ~Frame()
    {
        actor.vulkan().stress={};
        for(auto* b:{&input,&upload,&state,&next,&work,&report}) b->destroy(pass.device);
    }

    bool init(NpScene& scene,const VolumePlan::Material* materials,PxU32 count)
    {
        auto& ctx=pass.ctx;
        if(!plan.build(actor.getDeformableVolumeAuxData(),actor.getSimulationMesh(),actor.getCollisionMesh(),
                       materials,count,actor.getCore().getCore().initialRotation,ctx.properties.limits.maxStorageBufferRange))
            return false;
        const auto* mesh=static_cast<const Gu::TetrahedronMesh*>(actor.getCollisionMesh());
        const auto* indices=mesh->getGpuTetrahedrons();
        if(!indices) return false;
        const auto* bv=static_cast<const Gu::BVTetrahedronMesh*>(mesh)->mGRB_BV32Tree;
        if(!bv || !tree.build(mesh->getNbVertices(),mesh->getNbTetrahedrons(),indices,mesh->has16BitIndices(),
                            bv->mNbPackedNodes,bv->mPackedNodes)) return false;
        const auto l=plan.layout();
        const auto& schedule=plan.schedule();
        time.wakeReset=.4f; // PxgSoftBodyCore::finalizeVelocities resets the device counter to 0.4 s.
        disableSleep=scene.getFlags().isSet(PxSceneFlag::eDISABLE_SLEEPING);
        if(!cached.resize(count,VolumePlan::Material{})) return false;
        std::memcpy(cached.begin(),materials,count*sizeof(*materials));
        return pass.init() && input.create(ctx,schedule.inputBytes(l),false) &&
               state.create(ctx,schedule.stateBytes(l),false) && next.create(ctx,state.size,false) &&
               work.create(ctx,schedule.workBytes(l)+32,false) && report.create(ctx,80,true,false,true);
    }

    bool refresh(const VolumePlan::Material* materials,PxU32 count)
    {
        static_assert(sizeof(VolumePlan::Material)==32,"packed material expected");
        if(count==cached.size() && !std::memcmp(cached.begin(),materials,count*sizeof(*materials))) return true;
        if(!cached.resize(count,VolumePlan::Material{}) || !plan.refresh(materials,count))
        {
            cached.clear();
            return false;
        }
        std::memcpy(cached.begin(),materials,count*sizeof(*materials));
        needsUpload=true;
        return true;
    }

    bool record(VkCommandBuffer cmd,NpScene& scene,bool tgs,bool forces,float dt,PxU32 pos)
    {
        const auto& core=actor.getCore().getCore();
        if(!pos) return false;
        const auto gravity=scene.getScScene().getGravity();
        Dy::BiasCoefficientCollection bias;
        bias.set(true,tgs,pos);
        time.gx=gravity.x;
        time.gy=gravity.y;
        time.gz=gravity.z;
        time.dt=dt;
        time.positionIterations=tgs?pos:0;
        time.velocityScale=tgs?bias.particlesAndDeformables:1.f;
        time.forcesEachStep=tgs && forces;
        if(!initialized || actor.vulkan().wakeDirty) wake=core.wakeCounter;
        mask=PxU32(core.dirtyFlags);
        const auto l=plan.layout();
        const auto& schedule=plan.schedule();
        PxU32 flags=0;
        if(core.actorFlags&PxActorFlag::eDISABLE_GRAVITY) flags|=VolumeLayout::NoGravity;
        if(core.bodyFlags&PxDeformableBodyFlag::eENABLE_SPECULATIVE_CCD) flags|=VolumeLayout::Speculative;
        if(core.bodyFlags&PxDeformableBodyFlag::eKINEMATIC) flags|=VolumeLayout::Kinematic;
        if(core.volumeFlags&PxDeformableVolumeFlag::ePARTIALLY_KINEMATIC) flags|=VolumeLayout::Partial;
        VolumeLayout::Body body={0,0,0,0,flags,core.linearDamping,core.maxLinearVelocity,0,
                                       core.settlingThreshold,core.sleepThreshold,core.settlingDamping,0};
        const auto& targets=actor.vulkan().targets;
        const bool bound=targets.buffer && (flags&(VolumeLayout::Kinematic|VolumeLayout::Partial));
        if(bound && (targets.range!=16ull*l.vertices || targets.buffer==input.handle)) return false;
        if(needsUpload)
        {
            if(!upload.handle && !upload.create(pass.ctx,input.size,true)) return false;
            if(!plan.write(upload.mapped,upload.size,body)) return false;
        }
        // Keep cooked topology, weights and elastic data resident across frames.
        // The three destination regions are disjoint, including on first use.
        if(needsUpload)
        {
            const VkDeviceSize start=sizeof(body)+(bound?16ull*l.vertices:0);
            const VkBufferCopy copy={start,start,input.size-start};
            vkCmdCopyBuffer(cmd,upload.handle,input.handle,1,&copy);
        }
        plan.setGeometry(body);
        if(bound) body.flags|=VolumeLayout::Targets;
        vkCmdUpdateBuffer(cmd,input.handle,0,sizeof(body),&body);
        if(bound)
        {
            VkMemoryBarrier barrier={};
            barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
            barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,1,&barrier,0,nullptr,0,nullptr);
            const VkBufferCopy copy={targets.offset,sizeof(VolumeLayout::Body),targets.range};
            vkCmdCopyBuffer(cmd,targets.buffer,input.handle,1,&copy);
        }
        if(!initialized)
        {
            // Initialize only private state. The application owns the first
            // three streams and none of its updates may race the fill.
            const VkDeviceSize start=l.stateBytes()-16;
            vkCmdFillBuffer(cmd,state.handle,start+16,state.size-start-16,0);
        }
        if(!initialized || actor.vulkan().wakeDirty)
            vkCmdUpdateBuffer(cmd,state.handle,l.stateBytes()-16,4,&wake);
        if(!actor.vulkan().streams.gather(cmd,state,l,initialized?mask:PxU32(Field::eALL)) ||
           !pass.prepare(cmd,l,time,input,state,next,work,&schedule) ||
           !tree.refit(cmd,next,2*l.vertices,work,(flags&VolumeLayout::Speculative)!=0,actor.getShape()->getContactOffset()) ||
           !stress.predict(cmd,l,next,work) ||
           !contacts.record(cmd,tree,stress,next,work,actor.vulkan().streams.get(Field::eREST_POSITION_INVMASS),time)) return false;
        return true;
    }

    void readPrediction(VkCommandBuffer cmd)
    {
        const VkBufferCopy copies[]={{0,0,16},{work.size-32,16,32}};
        vkCmdCopyBuffer(cmd,work.handle,report.handle,2,copies);
        contacts.report(cmd,report);
    }

    bool predicted(VolumePairs::Body& body,PxU32& capacity)
    {
        const auto* raw=static_cast<const PxU32*>(report.mapped);
        if(raw[0] || raw[12] || raw[13]>capacity) return false;
        capacity-=raw[13];
        PxVec4 summary[2];
        std::memcpy(summary,raw+4,32);
        const PxBounds3 bounds(summary[0].getXYZ(),summary[1].getXYZ());
        if(!bounds.isValid() || bounds.isEmpty() || !PxIsFinite(summary[0].w) ||
           summary[0].w<0 || summary[0].w!=summary[1].w) return false;
        const auto& aux=*static_cast<const Gu::DeformableVolumeAuxData*>(actor.getDeformableVolumeAuxData());
        const auto l=plan.layout();
        body={&actor,&tree,&next,&work,cached.begin(),cached.size(),summary[0].w,l.vertices,l.tets,
              l.collision,tree.tetCount(),aux.mTetsRemapSize,0,0,0,0,needsUpload};
        return actor.vulkan().element->update(bounds,summary[0].w);
    }

    // capture() visits each member once. Each selected pass has private
    // buffers; shared contact and attachment work stays outside the batch.
    template<typename Select,typename Record>
    static bool batch(const PxArray<Frame*>& active,Select select,Record record)
    {
        VolumeMotion* passes[16];
        PxU32 n=0;
        for(auto* frame:active)
        {
            if(!select(frame)) continue;
            passes[n++]=&frame->pass;
            if(n==sizeof(passes)/sizeof(passes[0]))
            {
                if(!record(passes,n)) return false;
                n=0;
            }
        }
        return !n || record(passes,n);
    }

    static bool all(Frame*) { return true; }

    bool validate(PxU32& error)
    {
        tree.complete();
        contacts.complete();
        anchors.complete(actor);
        if(upload.handle) upload.destroy(pass.device);
        const auto* raw=static_cast<const PxU32*>(report.mapped);
        error=raw[0];
        if(error) return false;
        PxVec4 summary[3];
        std::memcpy(summary,raw+4,sizeof(summary));
        const PxBounds3 bounds(summary[0].getXYZ(),summary[1].getXYZ());
        const float counter=summary[2].x;
        if(!PxIsFinite(summary[0].w) || summary[0].w<0 || summary[1].w!=summary[0].w) return false;
        if(!bounds.isValid() || bounds.isEmpty() || !PxIsFinite(counter) || counter<0) return false;
        return true;
    }

    bool publish(VkCommandBuffer cmd)
    {
        if(!actor.vulkan().streams.publish(cmd,next,plan.layout())) return false;
        stress.publish(cmd);
        return true;
    }
    void commit()
    {
        const auto* raw=static_cast<const PxU32*>(report.mapped);
        PxVec4 summary[3];
        std::memcpy(summary,raw+4,sizeof(summary));
        const PxBounds3 bounds(summary[0].getXYZ(),summary[1].getXYZ());
        const float counter=summary[2].x;
        stress.complete(actor.vulkan());
        PxSwap(next,state);
        auto& core=actor.getCore().getCore();
        actor.vulkan().wakeDirty=false;
        core.dirtyFlags=Field::eNONE;
        core.dirty=false;
        if(!disableSleep && raw[15]) actor.vulkan().completed=counter>0?VolumeActor::Wake:VolumeActor::Sleep;
        actor.vulkan().bounds=bounds;
        actor.vulkan().contactDistance=summary[0].w;
        needsUpload=false;
        initialized=true;
    }
};

SceneVolumes::~SceneVolumes()
{
    PX_DELETE(bridge);
    PX_DELETE(tetPairs);
    PX_DELETE(surfaceLinks);
    PX_DELETE(surfaceContacts);
    PX_DELETE(particleContacts);
    PX_DELETE(pairs);
    for(auto* frame:members) PX_DELETE(frame);
}
void SceneVolumes::remove(NpDeformableVolume& actor)
{
    for(PxU32 i=0;i<members.size();++i)
    {
        auto* frame=members[i];
        if(&frame->actor!=&actor) continue;
        if(frame->initialized) actor.getCore().getCore().dirtyFlags=Field::eALL;
        frames.findAndReplaceWithLast(frame);
        members.replaceWithLast(i);
        PX_DELETE(frame);
        if(pairs) pairs->invalidate();
        if(tetPairs) tetPairs->invalidate();
        break;
    }
    prepared=false;
}

bool SceneVolumes::attach(NpScene& scene,NpDeformableVolume& actor)
{
    Frame* frame=nullptr;
    for(auto* f:members)
        if(&f->actor==&actor) { frame=f; break; }
    auto& state=actor.vulkan();
    const auto& core=actor.getCore().getCore();
    if(!frame && PxU32(core.dirtyFlags)!=PxU32(Field::eALL))
        return reject("initialize and mark all four device arrays before the first step.");

    PxShape& shape=*actor.getShape();
    PxInlineArray<PxDeformableVolumeMaterial*,4> sources;
    PxInlineArray<VolumePlan::Material,4> materials;
    const PxU32 count=shape.getNbMaterials();
    if(!count || !sources.resize(count,nullptr) || !materials.resize(count,VolumePlan::Material{}) ||
       shape.getDeformableVolumeMaterials(sources.begin(),count)!=count) return reject("invalid material bindings.");
    for(PxU32 i=0;i<count;++i)
    {
        if(!sources[i] || !DeformableMaterials::snapshot(scene,state.ctx,*sources[i],materials[i]))
            return reject("material missing from scene.");
        if(materials[i].threshold!=PX_MAX_F32) return reject("plasticity is not connected.");
    }
    if(!frame)
    {
        frame=PX_NEW(Frame)(actor);
        if(!frame || !frame->init(scene,materials.begin(),count) || !members.pushBack(frame))
        {
            PX_DELETE(frame);
            return reject("cannot prepare cooked volume geometry or allocate device state.");
        }
    }
    else if(!frame->refresh(materials.begin(),count)) return reject("invalid material update.");
    refreshRigidFilters(actor);
    if(pairs && (frame->needsUpload || frame->filterRevision!=state.filterRevision)) pairs->invalidate();
    frame->filterRevision=state.filterRevision;
    if(!frame->stress.prepare(actor,materials.begin(),count,frame->needsUpload))
        return reject("cannot prepare stress output. Check GPU collision topology, material indices, memory and material parameters.");
    if(!frame->contacts.prepare(actor,frame->tree,materials.begin(),count,frame->needsUpload,
                                scene.getGpuDynamicsConfig().maxDeformableVolumeContacts))
        return reject("cannot prepare self collision geometry, material bindings or contact buffers.");
    return true;
}

bool SceneVolumes::capture(NpScene& scene,PxDeformableVolume* const* actors,PxU32 count,bool tgs,bool substeps,float dt)
{
    prepared=false;
    edges.clear();
    shapes.clear();
    systems=nullptr;
    driveParticles=false;
    broad=count>1 || scene.getNbPBDParticleSystems() || scene.getNbActors(PxActorTypeFlag::eRIGID_STATIC|PxActorTypeFlag::eRIGID_DYNAMIC)!=0;
    pos=vel=0;
    exchange=anchorExchange=false;
    dynamic=scene.getNbArticulations()!=0;
    broad|=dynamic;
    hasTetPairs=false;
    for(const auto* actor:scene.getVulkanDynamics())
    {
        const auto& core=actor->getCore();
        if((core.getActorFlags()&PxActorFlag::eDISABLE_SIMULATION) || (core.getFlags()&PxRigidBodyFlag::eKINEMATIC)) continue;
        dynamic=true;
        break;
    }
    if(!count || !actors) return false;
    const PxU32 surfaceCount=scene.getNbDeformableSurfaces();
    surfacePairs.clear();
    if(surfaceCount)
    {
        // Capture the common iteration budget before either prediction
        // fixes its substep. No CPU access to per-vertex simulation data.
        broad=true;
        mixedCapacity=PxMin(scene.getGpuDynamicsConfig().maxDeformableVolumeContacts,
                            scene.getGpuDynamicsConfig().maxDeformableSurfaceContacts);
        PxInlineArray<PxDeformableSurface*,8> surfaces;
        if(!surfaces.resize(surfaceCount) || scene.getDeformableSurfaces(surfaces.begin(),surfaceCount)!=surfaceCount)
            return false;
        for(auto* surface:surfaces)
        {
            if(static_cast<NpDeformableSurface*>(surface)->vulkan().linkIndex==PX_MAX_U32) continue;
            PxU32 p,v;
            surface->getSolverIterationCounts(p,v);
            pos=PxMax(pos,p);
            // PxgGpuContext::doPreIntegrationTaskCommon excludes cloth from
            // the global velocity budget. The volume still solves it.
        }
    }
    for(PxU32 i=0;i<count;++i)
    {
        auto& actor=static_cast<NpDeformableVolume&>(*actors[i]);
        if(!attach(scene,actor)) return false;
    }
    if(members.size()!=count || !frames.reserve(count)) return reject("volume registration mismatch.");
    frames.clear();
    bool changed=false;
    for(auto* member:members)
    {
        auto& actor=member->actor;
        auto& state=actor.vulkan();
        // Keep sleeping bounds in broad phase. Nodes woken there join
        // the GPU active list on the next pre-integration, as in CUDA.
        const bool active=member->disableSleep || state.wakeDirty || !state.sleeping();
        const PxU32 index=active?frames.size():PX_MAX_U32;
        // activateSoftbody reloads the device counter from the public one.
        if(active && state.batchIndex==PX_MAX_U32) state.wakeDirty=true;
        changed|=state.batchIndex!=index;
        state.batchIndex=index;
        if(!active)
        {
            // A formerly isolated volume still needs a broad-phase entry
            // to be woken by an actor inserted while it was sleeping.
            if(broad && !state.element->restore()) return false;
            continue;
        }
        frames.pushBack(member);
        if(!actor.vulkan().tetAttachments.empty()) hasTetPairs=broad=true;
        const PxU32 iterations=actor.getCore().getCore().solverIterationCounts;
        pos=PxMax(pos,iterations&255);
        vel=PxMax(vel,iterations>>8);
    }
    if(changed)
    {
        if(pairs) pairs->invalidate();
        if(tetPairs) tetPairs->invalidate();
    }
    count=frames.size();
    if(!count) return true;
    if(!pos || !bodies.resize(count)) return reject("volume registration mismatch.");
    auto& stream=frames[0]->pass;
    if(!broad) frames[0]->actor.vulkan().element->isolate();
    if(!stream.begin()) return false;
    for(PxU32 i=0;i<count;++i)
    {
        auto& f=*frames[i];
        if(!f.record(stream.cmd,scene,tgs,substeps,dt,pos)) return reject("volume prediction failed.");
        if(broad) f.readPrediction(stream.cmd);
    }
    if(broad)
    {
        if(!stream.finish()) return false;
        capacity=rigidCapacity=scene.getGpuDynamicsConfig().maxDeformableVolumeContacts;
        for(PxU32 i=0;i<count;++i)
            if(!frames[i]->predicted(bodies[i],capacity)) return reject("invalid volume prediction or contact capacity.");
    }
    prepared=true;
    return true;
}

bool SceneVolumes::collect(IG::SimpleIslandManager& manager,PxsContext& ll,SceneSDF& sdf)
{
    // Broad phase has now created the current step's interactions.
    // Preserve scene order without storing the full cross product.
    if(!frames.empty())
    {
        auto& scene=*frames[0]->actor.getNpScene();
        const PxU32 count=scene.getNbDeformableSurfaces();
        PxInlineArray<PxDeformableSurface*,8> surfaces;
        if(count && (!surfaces.resize(count) || scene.getDeformableSurfaces(surfaces.begin(),count)!=count)) return false;
        for(auto* base:surfaces)
        {
            auto* surface=static_cast<NpDeformableSurface*>(base);
            if(surface->vulkan().linkIndex==PX_MAX_U32) continue;
            for(auto* frame:frames)
            {
                const auto flags=femPairFlags(surface->getCore(),frame->actor.getCore());
                if(!useFemContact(flags)) continue;
                if(!surfacePairs.pushBack(SurfaceVolumePair{surface,&frame->actor})) return false;
            }
        }
    }
    for(auto* frame:frames)
        if(dynamicVolumeAnchors(frame->actor)) anchorExchange=exchange=true;
    const auto& islandSim=manager.getAccurateIslandSim();
    for(PxU32 i=0;i<islandSim.getNbActiveIslands();++i)
    {
        const auto& island=islandSim.getIsland(islandSim.getActiveIslands()[i]);
        START_ENUMERATING_ISLAND_EDGES(IG::Edge::eSOFT_BODY_CONTACT)
        {
            GET_CURRENT_ISLAND_EDGE
            auto* pair=static_cast<Sc::ShapeInteraction*>(manager.getInteractionFromEdgeIndex(edgeId));
            if(!prepared) return false;
            // Attachment edges have no shape interaction. Their constraints
            // are collected directly from the volume's live attachment list.
            const PxU32 flags=pair?PxU32(pair->getPairFlags()):0;
            if(useFemContact(flags))
            {
                const bool first=pair->getActor0().getActorType()==PxActorType::eDEFORMABLE_VOLUME;
                auto& source=first?pair->getActor0():pair->getActor1();
                auto& other=first?pair->getShape1():pair->getShape0();
                if(source.getActorType()!=PxActorType::eDEFORMABLE_VOLUME) return false;
                const PxU32 a=static_cast<VolumeElement&>(source).index();
                if(a==PX_MAX_U32) { GET_NEXT_ISLAND_EDGE continue; }
                if(a>=frames.size()) return false;
                if(other.getActor().getActorType()==PxActorType::eDEFORMABLE_VOLUME)
                {
                    const PxU32 b=static_cast<VolumeElement&>(other.getActor()).index();
                    if(b==PX_MAX_U32) { GET_NEXT_ISLAND_EDGE continue; }
                    if(a==b || b>=frames.size() || !edges.pushBack(VolumePairs::Edge{a,b})) return false;
                }
                else if(!other.getActor().isParticleSystem() &&
                        other.getActor().getActorType()!=PxActorType::eDEFORMABLE_SURFACE)
                {
                    const auto& geometry=other.getCore().getGeometry();
                    const bool prescribed=!other.getActor().isStaticRigid();
                    size_t driverKey=0;
                    VolumeRigid::Motion motion;
                    PxMemZero(&motion,sizeof(motion));
                    float bias=bodies[a].actor->getCore().getMaxPenetrationBias();
                    if(prescribed)
                    {
                        const auto id=other.getActor().getNodeIndex();
                        auto* actor=other.getActor().getPxActor();
                        if(!actor || id.index()>=islandSim.getNbNodes()) return false;
                        driverKey=reinterpret_cast<size_t>(actor);
                        const PxsBodyCore* core=nullptr;
                        if(other.getActor().getActorType()==PxActorType::eARTICULATION_LINK)
                        {
                            motion.tag=id.linkData();
                            if(!(motion.tag&1)) return false;
                            core=&static_cast<NpArticulationLink*>(actor)->getCore().getCore();
                        }
                        else
                        {
                            if(other.getActor().getActorType()!=PxActorType::eRIGID_DYNAMIC) return false;
                            const auto* body=static_cast<PxsRigidBody*>(islandSim.getObject(id,IG::Node::eRIGID_BODY_TYPE));
                            if(!body) return false;
                            core=&body->getCore();
                        }
                        const auto& c=*core;
                        bias=PxMax(bias,c.maxPenBias);
                        motion.center=c.body2World.p;
                        if(!motion.tag && (c.mFlags&PxRigidBodyFlag::eKINEMATIC)) motion.locks=PxU32(c.lockFlags);
                        else
                        {
                            if(!dynamic || id.index()>=0x80000000u || !islandSim.getNode(id).isActive()) return false;
                            exchange=true;
                            motion.locks=0x80000000u|id.index();
                        }
                        motion.linear=c.linearVelocity;
                        motion.angular=c.angularVelocity;
                    }
                    VolumeRigid::Kind kind;
                    float radius=0;
                    PxVec3 extents(PxZero);
                    PxVec4 scaleRotation(0,0,0,1);
                    PxRefCounted* mesh=nullptr;
                    PxU32 slot=PX_MAX_U32;
                    switch(geometry.getType())
                    {
                        case PxGeometryType::ePLANE: kind=VolumeRigid::Plane; break;
                        case PxGeometryType::eSPHERE:
                            kind=VolumeRigid::Sphere;
                            radius=static_cast<const PxSphereGeometry&>(geometry).radius;
                            break;
                        case PxGeometryType::eCAPSULE:
                        {
                            kind=VolumeRigid::Capsule;
                            const auto& capsule=static_cast<const PxCapsuleGeometry&>(geometry);
                            radius=capsule.radius;
                            extents.x=capsule.halfHeight;
                            break;
                        }
                        case PxGeometryType::eBOX:
                            kind=VolumeRigid::Box;
                            extents=static_cast<const PxBoxGeometry&>(geometry).halfExtents;
                            break;
                        case PxGeometryType::eCONVEXCORE:
                        {
                            const auto& core=static_cast<const PxConvexCoreGeometry&>(geometry);
                            if(!coreDimensions(core,extents)) return false;
                            kind=VolumeRigid::Core;
                            radius=core.getMargin();
                            slot=PxU32(core.getCoreType());
                            break;
                        }
                        case PxGeometryType::eCONVEXMESH:
                        {
                            kind=VolumeRigid::Hull;
                            const auto& hull=static_cast<const PxConvexMeshGeometry&>(geometry);
                            mesh=hull.convexMesh;
                            extents=hull.scale.scale;
                            const auto& axes=hull.scale.rotation;
                            scaleRotation=PxVec4(axes.x,axes.y,axes.z,axes.w);
                            break;
                        }
                        case PxGeometryType::eTRIANGLEMESH:
                        {
                            kind=VolumeRigid::Terrain;
                            const auto& g=static_cast<const PxTriangleMeshGeometry&>(geometry);
                            mesh=g.triangleMesh;
                            if(g.triangleMesh->getSDF())
                            {
                                kind=VolumeRigid::Sdf;
                                slot=sdf.indexOf(other.getCore());
                                if(slot==PX_MAX_U32) return false;
                            }
                            extents=g.scale.scale;
                            const auto& axes=g.scale.rotation;
                            scaleRotation=PxVec4(axes.x,axes.y,axes.z,axes.w);
                            break;
                        }
                        case PxGeometryType::eHEIGHTFIELD:
                        {
                            kind=VolumeRigid::Terrain;
                            const auto& g=static_cast<const PxHeightFieldGeometry&>(geometry);
                            mesh=g.heightField;
                            extents=PxVec3(g.rowScale,g.heightScale,g.columnScale);
                            break;
                        }
                        default: return reject("unsupported rigid shape in deformable volume pair.");
                    }
                    const auto& pose=ll.getTransformCache().getTransformCache(other.getElementID()).transform;
                    const auto* indices=other.getCore().getMaterialIndices();
                    auto& materials=*ll.getMaterialManager();
                    if(!pose.isValid() || !indices || indices[0]>=materials.getMaxSize()) return false;
                    const auto& m=*materials.getMaterial(indices[0]);
                    auto& v=*bodies[a].actor;
                    const float rest=v.getShape()->getRestOffset()+other.getRestOffset();
                    const float dist=bodies[a].distance+other.getContactOffset();
                    const auto& q=pose.q;
                    if(!PxIsFinite(rest) || !PxIsFinite(dist) || !shapes.pushBack(VolumeRigid::Shape{
                        PxVec4(pose.p,dist),PxVec4(q.x,q.y,q.z,q.w),
                        a,m.fricCombineMode,kind,m.dynamicFriction,bias,rest,radius,extents,scaleRotation,mesh,kind==VolumeRigid::Sdf?&sdf:nullptr,slot,0,0,driverKey,motion}))
                        return false;
                }
            }
            GET_NEXT_ISLAND_EDGE
        }
    }
    return true;
}

bool SceneVolumes::beginIterations(VkCommandBuffer cmd,VolumeIsland* island)
{
    target=cmd;
    activeBridge=island;
    if(systems && !systems->fem.empty())
    {
        if(!particleContacts) particleContacts=PX_NEW(VolumeParticles)(frames[0]->pass.ctx);
        if(!particleContacts || !particleContacts->prepare(cmd,bodies.begin(),bodies.size(),frames[0]->time,
                                                          systems->fem.begin(),systems->fem.size())) return false;
    }
    // World and static targets share one rigid ID in the attachment pool.
    VolumeAnchors::Counts counts;
    anchored=false;
    for(auto* frame:frames)
    {
        if(!frame->anchors.collect(frame->actor,counts)) return false;
        anchored|=frame->anchors.active();
    }
    for(auto* frame:frames)
        if(!frame->anchors.prepare(cmd,frame->actor,frame->next,frame->work,frame->time,counts,island)) return false;
    if(hasTetPairs)
    {
        if(!tetPairs) tetPairs=PX_NEW(VolumeTetPairs)(frames[0]->pass.ctx);
        if(!tetPairs || !tetPairs->prepare(cmd,bodies.begin(),bodies.size())) return false;
    }
    if(!shapes.empty() || !edges.empty())
    {
        if(!pairs) pairs=PX_NEW(VolumePairs)(frames[0]->pass.ctx);
        if(!pairs || !pairs->prepare(cmd,bodies.begin(),bodies.size(),edges,capacity,frames[0]->time,shapes,rigidCapacity,island)) return false;
    }
    return true;
}

bool SceneVolumes::iterate(PxU32 i)
{
    // With cloth, the first propagation belongs to the cloth group
    // during position iterations and to the volume during velocity iterations.
    const bool clothStep=!driveParticles && systems && i<pos;
    const bool staged=!clothStep && systems && systems->hasLinks && exchange && activeBridge->hasLinks();
    if(driveParticles && !systems->projectFem(i,staged)) return false;
    if(!anchored && frames.size()>1)
    {
        if(i<pos && !Frame::batch(frames,[](Frame* f){ return f->time.positionIterations!=0; },
                                   VolumeMotion::stepBatch)) return false;
        if(!Frame::batch(frames,Frame::all,[&](VolumeMotion* const* passes,PxU32 n){
            return VolumeMotion::solveElasticBatch(passes,n,i>=pos);
        })) return false;
    }
    else for(auto* frame:frames)
    {
        if(i<pos && frame->time.positionIterations && !frame->pass.step()) return false;
        if(!frame->pass.solveElastic(i>=pos)) return false;
        // Attachments and rigid contacts share the vertex mass split.
        if(frame->anchors.hasPrescribedMotion() && i && i<=frame->time.positionIterations)
            frame->anchors.dispatch(target,3);
        frame->anchors.dispatch(target,1);
    }
    if(exchange && !activeBridge->snapshot(true,clothStep || (systems && systems->hasLinks))) return false;
    if(!shapes.empty())
    {
        pairs->countRigid(target,bodies.begin(),bodies.size(),i>0 && i<=frames[0]->time.positionIterations,anchored);
    }
    if(anchored) for(auto* frame:frames) frame->anchors.dispatch(target,2,i);
    if(anchorExchange)
    {
        activeBridge->applyAnchors(staged);
        if(!shapes.empty() && !activeBridge->refresh()) return false;
    }
    if(!shapes.empty())
    {
        pairs->solveRigid(target,bodies.begin(),bodies.size(),anchored);
        if(exchange) activeBridge->apply(staged && !anchorExchange);
    }
    if(!Frame::batch(frames,[&](Frame* f){ return f->anchors.active() || !shapes.empty(); },
                     VolumeMotion::applyExternalBatch)) return false;
    if(hasTetPairs)
    {
        if(!tetPairs->project(target,bodies.begin(),bodies.size())) return false;
        if(!Frame::batch(frames,[](Frame* f){ return !f->actor.vulkan().tetAttachments.empty(); },
                         VolumeMotion::applyExternalBatch)) return false;
    }
    for(auto* frame:frames) if(!frame->contacts.solve(i==0)) return false;
    if(!edges.empty() && !pairs->solve(target,bodies.begin(),bodies.size(),i==0)) return false;
    if(!Frame::batch(frames,[&](Frame* f){ return !edges.empty() || f->contacts.enabled(); },
                     VolumeMotion::applyExternalBatch)) return false;
    if(systems && !systems->fem.empty() && particleContacts->active())
    {
        if(!particleContacts->solve(target,i)) return false;
        if(!Frame::batch(frames,Frame::all,VolumeMotion::applyExternalBatch)) return false;
    }
    if(driveParticles) systems->applyFem();
    return true;
}

bool SceneVolumes::finishIterations()
{
    if(driveParticles && !systems->finishFem()) return false;
    activeBridge=nullptr;
    if(!Frame::batch(frames,Frame::all,VolumeMotion::finalizeBatch)) return false;
    for(auto* frame:frames)
        if(!frame->stress.evaluate(frame->plan.layout()) ||
           !frame->pass.report(frame->work,frame->next,frame->report)) return false;
    // The existing 80-byte report ends in four words: shared status,
    // cross-volume (or isolated self), rigid and particle contact counts.
    auto& report=frames[0]->report;
    if(!shapes.empty() || !edges.empty())
        pairs->report(target,report,frames.size()>1,!edges.empty(),!shapes.empty());
#if PX_ENABLE_SIM_STATS
    if(!broad && frames[0]->contacts.enabled())
    {
        const VkBufferCopy self={4,68,4};
        vkCmdCopyBuffer(target,frames[0]->contacts.contactStream().handle,report.handle,1,&self);
    }
    if(systems && !systems->fem.empty() && particleContacts->active())
    {
        const VkBufferCopy particles={4,76,4};
        vkCmdCopyBuffer(target,particleContacts->contactStream().handle,report.handle,1,&particles);
    }
#endif
    return true;
}

bool SceneVolumes::configureRigidIterations(PxU32 positions,PxU32 velocities)
{
    if(!broad || !prepared || inFlight || pos>positions || vel>velocities || positions>255 || velocities>255) return false;
    // Prediction and contact mapping use the whole frame. Only now do
    // we know which rigid bodies woke up during island generation.
    pos=positions;
    vel=velocities;
    Dy::BiasCoefficientCollection bias;
    const bool tgs=frames[0]->time.positionIterations!=0;
    bias.set(true,tgs,pos);
    for(auto* frame:frames)
    {
        auto& time=frame->time;
        time.positionIterations=tgs?pos:0;
        time.velocityScale=tgs?bias.particlesAndDeformables:1.f;
    }
    return true;
}

bool SceneVolumes::couple(TgsBodies& solver,PxU32 positions,PxU32 velocities,bool forces,
                          SceneParticles* particles,bool standalone,SceneArticulations* links,
                          const Buffer* prescribedStatus,PxU32 nodes,bool frictionEveryIteration)
{
    systems=particles;
    driveParticles=systems!=nullptr;
    if((prescribedStatus && !links) || (links && standalone) || !configureRigidIterations(positions,velocities)) return false;
    if(exchange)
    {
        if(!bridge) bridge=PX_NEW(VolumeIsland)(solver.ctx);
        if(!bridge || !bridge->prepare(solver,links,prescribedStatus,nodes)) return false;
    }
    for(auto* frame:frames)
    {
        auto& time=frame->time;
        if(!frame->pass.resume(solver.cmd,time)) return false;
        frame->stress.resume(solver.cmd);
        frame->contacts.resume(solver.cmd,time);
    }
    if(!beginIterations(solver.cmd,exchange?bridge:nullptr)) return false;
    inFlight=true;
    if(standalone)
    {
        for(PxU32 i=0;i<pos+vel;++i) if(!iterate(i)) return false;
        return finishIterations();
    }
    if(prescribedStatus) return links->recordStandalone(solver.cmd,pos,vel,frictionEveryIteration,this);
    return solver.solveContactIsland(pos,vel,forces,links?links->iterations():nullptr,this);
}

bool SceneVolumes::beginSurface(VkCommandBuffer cmd,VolumeIsland* island,const SurfaceLinks::Body* ss,PxU32 count,PxU32 vertices,
                                float dt,Buffer& state,Buffer& control,SceneParticles* particles)
{
    systems=particles;
    if(!prepared || !broad || inFlight || (exchange && !island)) return false;
    prepared=false;
    for(auto* frame:frames)
    {
        if(!frame->pass.resume(cmd,frame->time)) return false;
        frame->stress.resume(cmd);
        frame->contacts.resume(cmd,frame->time);
    }
    if(!beginIterations(cmd,exchange?island:nullptr)) return false;
    if(hasSurfaceContacts())
    {
        if(!surfaceContacts) surfaceContacts=PX_NEW(SurfaceVolumeContacts)(frames[0]->pass.ctx);
        if(!surfaceContacts || !surfaceContacts->prepare(cmd,ss,count,vertices,dt,state,control,bodies.begin(),
            bodies.size(),surfacePairs,mixedCapacity)) return false;
    }
    if(!surfaceLinks) surfaceLinks=PX_NEW(SurfaceVolumeLinks)(frames[0]->pass.ctx);
    return surfaceLinks && surfaceLinks->prepare(cmd,ss,count,vertices,dt,state,control,bodies.begin(),bodies.size());
}
bool SceneVolumes::linked() const { return (surfaceLinks && surfaceLinks->active()) || hasSurfaceContacts(); }
bool SceneVolumes::solveSurface(PxU32 i)
{
    if(!iterate(i)) return false;
    if(surfaceLinks && surfaceLinks->active())
    {
        surfaceLinks->project(target,bodies.begin());
        if(!Frame::batch(frames,[](Frame* f){ return !f->actor.vulkan().surfaceLinks.empty(); },
                         VolumeMotion::applyExternalBatch)) return false;
    }
    if(hasSurfaceContacts())
    {
        surfaceContacts->project(target);
        if(!Frame::batch(frames,Frame::all,VolumeMotion::applyExternalBatch)) return false;
    }
    return true;
}

bool SceneVolumes::run(PxU32& error)
{
    overflow=false;
    if(!prepared) return true;
    prepared=false;
    auto& stream=frames[0]->pass;
    if(!inFlight)
    {
        if(exchange || (broad && !stream.begin())) return false;
        if(!beginIterations(stream.cmd,nullptr)) return false;
        for(PxU32 i=0;i<pos+vel;++i)
            if(!iterate(i)) return false;
        if(!finishIterations() || !stream.finish()) return false;
    }
    inFlight=false;
    // Only a verified, pre-publication contact overflow can be retried.
    // A failure in the subsequent commit must always invalidate the scene.
    if(!validate(error))
    {
        PxU32 other=0;
        overflow=error==0x4000u && systems && systems->validateFem(other);
        error|=other;
        return false;
    }
    if(systems && !systems->validateFem(error)) return false;
    ComputePass& out=systems?static_cast<ComputePass&>(*systems->stream):static_cast<ComputePass&>(stream);
    if(!out.begin() || !publish(out.cmd) || (systems && !systems->publishFem()) || !out.finish() ||
       (systems && !systems->completeFem(error))) return false;
    commit();
    return true;
}

bool SceneVolumes::validate(PxU32& error)
{
    const bool rigid=!shapes.empty(),coupled=rigid || !edges.empty();
#if PX_ENABLE_SIM_STATS
    // CUDA uses three independent pools. Self and cross-volume contacts
    // share one pool. Cloth-volume contacts and attachments are separate.
    const auto* demand=static_cast<const PxU32*>(frames[0]->report.mapped)+16;
    // Broad-phase prediction consumed one slot per self contact.
    PxU32 volume=broad ? rigidCapacity-capacity : 0;
    if(!edges.empty() || (!broad && frames[0]->contacts.enabled())) volume+=demand[1];
    peakContacts=PxMax(peakContacts,volume);
    if(rigid) peakContacts=PxMax(peakContacts,demand[2]);
    if(systems && !systems->fem.empty() && particleContacts->active())
        peakContacts=PxMax(peakContacts,demand[3]);
#endif
    if(hasTetPairs) tetPairs->complete();
    if(pairs && !pairs->completeRigid(rigid)) return false;
    if(coupled)
    {
        if(frames.size()>1) error=static_cast<const PxU32*>(frames[0]->report.mapped)[16];
        if(error) return false;
        pairs->complete();
    }
    // All frames own transient upload and contact state. Complete even
    // siblings following an overflow so the next capture can reuse them.
    bool valid=true;
    error=0;
    for(auto* frame:frames)
    {
        PxU32 reason=0;
        if(frame->validate(reason)) continue;
        valid=false;
        error|=reason?reason:1u;
    }
    if(hasSurfaceContacts())
    {
        PxU32 reason=0;
        if(!surfaceContacts->validate(reason)) { valid=false; error|=reason?reason:1u; }
    }
    return valid;
}
bool SceneVolumes::publish(VkCommandBuffer cmd)
{
    for(auto* frame:frames) if(!frame->publish(cmd)) return false;
    return true;
}
void SceneVolumes::commit()
{
    for(auto* frame:frames) frame->commit();
}
} }
