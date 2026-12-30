// SPDX-License-Identifier: Apache-2.0
#include "SceneSurfaces.h"
#include "SceneArticulations.h"
#include "SceneVolumes.h"
#include "SceneParticles.h"
#include "SurfaceParticles.h"
#include "VolumeIsland.h"
#include "SceneSDF.h"
#include "SurfaceSimulation.h"
#include "SurfaceLinks.h"
#include "DeformableMaterials.h"
#include "NpDeformableSurface.h"
#include "NpPBDParticleSystem.h"
#include "NpScene.h"
#include "NpShape.h"
#include "ScGpuActorSim.h"
#include "PxsContext.h"
#include "BpAABBManagerBase.h"
#include "PxsSimpleIslandManager.h"
#include "GuTriangleMesh.h"
#include "geometry/PxTriangleMeshGeometry.h"
#include <cstring>
#include <cmath>
#include "FemFilter.h"

namespace physx { namespace vk {
namespace {
using Field=PxDeformableSurfaceDataFlag;
bool reject(const char* why)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Vulkan surface: %s",why);
    return false;
}
float decode(PxU32 key)
{
    const PxU32 bits=key^((key&0x80000000u)?0x80000000u:0xffffffffu);
    float f;
    std::memcpy(&f,&bits,4);
    return f;
}
struct Solver : public PxUserAllocated
{
    SurfaceSimulation simulation;
    PxArray<SurfaceMaterial> materials;
    PxArray<PxU16> slots;
    PxArray<PxU32> faces;
    PxArray<float> contact;
    PxU32 activeEdges=0;
    PxU32 capacity=0;
    explicit Solver(Context& ctx):simulation(ctx) {}
};
}
// The GPU counter and the API counter have distinct lifetimes. A zero
// transition marks the node ready for island sleep, just as in ScScene.
class SurfaceElement final : public Sc::GPUActorSim
{
    NpDeformableSurface& actor;
public:
    SurfaceElement(Sc::Scene& scene,NpDeformableSurface& a)
        :GPUActorSim(scene,a.getCore(),&static_cast<NpShape*>(a.getShape())->getCore()),actor(a)
    {
        auto& islands=*scene.getSimpleIslandManager();
        mNodeIndex=islands.addNode(false,false,IG::Node::eDEFORMABLE_SURFACE_TYPE,this);
        islands.activateNode(mNodeIndex);
    }
    ~SurfaceElement() override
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
    void isolate() { destroyLowLevelVolume(); }
    bool update(const PxBounds3& bounds,float offset)
    {
        const PxU32 id=mShapeSim.getElementID();
        auto& scene=getScene();
        scene.getBoundsArray().setBounds(bounds,id);
        if(!mShapeSim.isInBroadPhase())
        {
            auto& cache=scene.getLowLevelContext()->getTransformCache();
            if(!cache.initEntry(id)) return false;
            addToAABBMgr(Bp::FilterType::DEFORMABLE_SURFACE);
            if(!mShapeSim.isInBroadPhase()) return false;
            cache.setTransformCache(PxTransform(PxIdentity),0,id);
        }
        else scene.getAABBManager()->getChangedAABBMgActorHandleMap().growAndSet(id);
        scene.updateContactDistance(id,offset);
        return true;
    }
    bool restore()
    {
        return mShapeSim.isInBroadPhase() || update(actor.vulkan().bounds,actor.getShape()->getContactOffset());
    }
    bool asleep()
    {
        auto& sim=getScene().getSimpleIslandManager()->getAccurateIslandSim();
        return sim.getActiveNodeIndex(mNodeIndex)==PX_INVALID_NODE;
    }
};

bool SurfaceActor::join(Sc::Scene& scene,NpDeformableSurface& actor)
{
    if(element) return false;
    element=PX_NEW(SurfaceElement)(scene,actor);
    pending=completed=None;
    wakeDirty=true;
    return element!=nullptr;
}
PxNodeIndex SurfaceActor::node() const { return element->getNodeIndex(); }
PxU32 SurfaceActor::connect(PxNodeIndex other)
{
    auto& islands=*element->getScene().getSimpleIslandManager();
    auto edge=islands.addContactManager(nullptr,element->getNodeIndex(),other,nullptr,IG::Edge::eFEM_CLOTH_CONTACT);
    islands.setEdgeConnected(edge,IG::Edge::eFEM_CLOTH_CONTACT);
    return edge;
}
void SurfaceActor::disconnect(PxU32 edge)
{
    element->getScene().getSimpleIslandManager()->removeConnection(edge);
}
void SurfaceActor::leave()
{
    restMaterials.clear();
    PX_DELETE(element);
    element=nullptr;
}
void SurfaceActor::setWake(float counter)
{
    pending=completed=None;
    wakeDirty=true;
    if(element) element->setActive(counter>0);
}
void SurfaceActor::endSimulation()
{
    // PxgSimulationController::updateScBodyAndShapeSim notifies the
    // island manager with the previous list, then builds the new list.
    // The third island pass has already run when the callback fires.
    if(element && pending!=None) element->setActive(pending==Wake);
    pending=completed;
    completed=None;
}
bool SurfaceActor::sleeping() const
{
    return !element || element->asleep();
}

struct SceneSurfaces::Frame : public PxUserAllocated
{
    NpDeformableSurface& actor;
    SurfaceActor& state;
    ComputePass pass;
    Solver* solver=nullptr;
    Buffer work,report,control;
    SurfaceTime time={};
    PxU32 iterations=0,updates=0,mask=0;
    bool initialized=false,disableSleep=false,resetHistory=true;
    PxU32 substeps=0,base=0;
    bool grouped=false,rebuilt=false,collide=false,gathered=false;
    bool active=true;
    bool isolated(NpScene& scene,SceneSurfaces& owner) const
    {
        return !owner.hasDynamics() && !scene.getNbActors(PxActorTypeFlag::eRIGID_DYNAMIC|PxActorTypeFlag::eRIGID_STATIC) &&
               scene.getNbDeformableSurfaces()==1 && !scene.getNbDeformableVolumes() && !scene.getNbPBDParticleSystems();
    }
    bool select(NpScene& scene,SceneSurfaces& owner)
    {
        // The GPU active list is captured before broad phase. An incoming
        // contact can wake the island now but integrates it next frame.
        const bool previous=active;
        active=state.wakeDirty || scene.getFlags().isSet(PxSceneFlag::eDISABLE_SLEEPING) || !state.sleeping();
        if(active && !previous) state.wakeDirty=true; // PxgSimulationController::activateCloth
        state.linkIndex=active?0u:PX_MAX_U32;
        // A body that slept alone has no broad-phase entry. Restore its
        // published root when a new partner appears, without integrating it.
        return active || isolated(scene,owner) || state.element->restore();
    }
    float filter=0;
    float wake=0;

    explicit Frame(NpDeformableSurface& surface):actor(surface),state(actor.vulkan()),pass(state.ctx) {}
    ~Frame()
    {
        PX_DELETE(solver);
        work.destroy(pass.device);
        report.destroy(pass.device);
        control.destroy(pass.device);
    }
    bool init()
    {
        return 96ull*state.vertices<=state.ctx.properties.limits.maxStorageBufferRange &&
               pass.createCommands() && work.create(state.ctx,96ull*state.vertices,false) &&
               report.create(state.ctx,64,true,false,true) && control.create(state.ctx,92ull+8ull*state.vertices,false,true);
    }
    bool plan(NpScene& scene,PxShape& shape,bool flatten,bool self)
    {
        const PxU32 count=shape.getNbMaterials();
        const PxU32 capacity=self && !grouped?scene.getGpuDynamicsConfig().maxDeformableSurfaceContacts:0;
        if(self && !grouped && !capacity) return false;
        PxInlineArray<PxDeformableSurfaceMaterial*,4> sources;
        PxArray<SurfaceMaterial> values;
        if(!count || !sources.resize(count,nullptr) || !values.resize(count) ||
           shape.getDeformableSurfaceMaterials(sources.begin(),count)!=count) return false;
        for(PxU32 i=0;i<count;++i)
        {
            DeformableMaterials::Surface mat;
            if(!sources[i] || !DeformableMaterials::snapshot(scene,state.ctx,*sources[i],mat)) return false;
            values[i]={PxVec4(mat.young,mat.poisson,mat.thickness,mat.damping),
                       mat.bendingStiffness,mat.bendingDamping,mat.friction,shape.getRestOffset()};
            if(i<state.restMaterials.size())
            {
                values[i].stiffness=state.restMaterials[i].stiffness;
                values[i].bendingDamping=state.restMaterials[i].bendingDamping;
            }
        }
        // On entry to a pool the existing motion buffers still contain the
        // adaptive query positions and bounds. Only the contact layout changes.
        const bool joining=grouped && solver && solver->faces.empty();
        if(solver && !joining && solver->capacity==capacity && solver->materials.size()==count && solver->materials[0].rest==values[0].rest)
        {
            if(!std::memcmp(solver->materials.begin(),values.begin(),count*sizeof(SurfaceMaterial))) return true;
            if(!pass.begin() || !solver->simulation.refreshMaterials(pass.cmd,solver->slots,values) || !pass.finish()) return false;
            solver->materials.swap(values);
            return true;
        }
        // Only commit a rest configuration after the complete model has
        // been accepted. Failed first captures may be corrected and retried.
        const PxU32 old=state.restMaterials.size();
        PxArray<SurfaceMaterial> initial;
        if(old<count)
        {
            if(!initial.resize(count)) return false;
            for(PxU32 i=0;i<count;++i) initial[i]=i<old?state.restMaterials[i]:values[i];
        }
        if(old) flatten=state.flatten;
        const auto* rest=old<count?initial.begin():state.restMaterials.begin();
        const auto* mesh=static_cast<const PxTriangleMeshGeometry&>(shape.getGeometry()).triangleMesh;
        SurfaceTopology topology;
        if(!mesh || mesh->getNbVertices()!=state.vertices ||
           !topology.cook(static_cast<const Gu::TriangleMesh&>(*mesh),values.begin(),count,flatten,rest)) return false;
        Solver* next=PX_NEW(Solver)(state.ctx);
        if(!next || !pass.begin() || !next->simulation.build(pass.cmd,state.vertices,topology,capacity,control) || !pass.finish())
        {
            PX_DELETE(next);
            return false;
        }
        next->simulation.complete();
        if(grouped)
        {
            if(!next->faces.resize(4*topology.triangles)) { PX_DELETE(next); return false; }
            std::memcpy(next->faces.begin(),topology.damping.begin(),16ull*topology.triangles);
            for(PxU32 j=0;j<topology.triangles;++j)
                next->activeEdges+=PxU32(next->faces[4*j+3]!=0);
            rebuilt=true;
        }
        if(old<count) state.restMaterials.swap(initial);
        state.flatten=flatten;
        next->contact.swap(topology.contact);
        next->materials.swap(values);
        next->slots.swap(topology.slots);
        next->capacity=capacity;
        if(!joining || solver->materials[0].rest!=next->materials[0].rest) resetHistory=true;
        PX_DELETE(solver);
        solver=next;
        return true;
    }
    SceneSurfaces* filterOwner=nullptr;
    bool captureRigid()
    {
        if(!filterOwner) return true;
        auto* scene=actor.getNpScene();
        if(!scene || !solver->simulation.capture(*scene,*filterOwner,actor,solver->contact,solver->materials))
            return reject("surface rigid contacts unavailable.");
        filterOwner=nullptr;
        return true;
    }
    bool prepare(NpScene& scene,SceneSurfaces& owner,bool tgs,float dt,bool share=false)
    {
        const auto& core=actor.getCore().getCore();
        PxShape& shape=*actor.getShape();
        const bool self=!(core.bodyFlags&PxDeformableBodyFlag::eDISABLE_SELF_COLLISION);
        if(collide!=self) resetHistory=true;
        collide=self;
        if(!plan(scene,shape,core.surfaceFlags.isSet(PxDeformableSurfaceFlag::eENABLE_FLATTENING),self))
            return reject("failed to build topology or resolve scene material bindings.");
        // Killed and suppressed pairs have distinct lifetimes, even
        // without callbacks. Capture once in begin(), after filtering.
        filterOwner=&owner;
        if(!grouped && !solver->simulation.filters(actor,state.filterRevision,resetHistory)) return false;
        const bool every=tgs && scene.getFlags().isSet(PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS);
        const auto gravity=scene.getScScene().getGravity();
        iterations=core.solverIterationCounts&255u;
        updates=core.nbCollisionPairUpdatesPerTimestep;
        PxU32 flags=tgs?SurfaceTime::Tgs:0u;
        if(tgs && !updates) flags|=SurfaceTime::Adaptive;
        if(tgs) flags|=every?SurfaceTime::EveryStep:SurfaceTime::Average;
        if(core.actorFlags&PxActorFlag::eDISABLE_GRAVITY) flags|=SurfaceTime::DisableGravity;
        substeps=core.nbCollisionSubsteps;
        if(self && (filter!=core.selfCollisionFilterDistance || time.offset!=shape.getContactOffset() ||
                    core.dirtyFlags.isSet(Field::eREST_POSITION))) resetHistory=true;
        filter=core.selfCollisionFilterDistance;
        time={state.vertices,flags,tgs?iterations:0,0,gravity.x,gravity.y,gravity.z,dt,
              core.linearDamping,core.maxLinearVelocity,shape.getRestOffset(),shape.getContactOffset(),
              core.settlingThreshold,core.sleepThreshold,core.settlingDamping,.4f};
        mask=initialized?PxU32(core.dirtyFlags):PxU32(Field::eALL);
        if(!initialized || state.wakeDirty) wake=core.wakeCounter;
        disableSleep=scene.getFlags().isSet(PxSceneFlag::eDISABLE_SLEEPING);
        if(!iterations || !(dt>0) || !std::isfinite(dt)) return false;
        gathered=false;
        if(isolated(scene,owner))
        {
            state.element->isolate();
            return true;
        }
        // cloth_preIntegrateLaunch leaves TGS positions untouched and
        // defers refitting until the solver requests a contact update.
        // Use the last published root (the cooked bounds on insertion).
        if(tgs) return state.element->update(state.bounds,time.offset);
        // A steady, isolated PGS surface and its particle partner can
        // predict independently. No callbacks, edits or topology changes
        // may observe a different order before both bounds are available.
        if(share && initialized && !resetHistory && !rebuilt && !mask && !state.wakeDirty)
        {
            owner.deferredSweep=this;
            return true;
        }
        if(!pass.begin() || !recordSweep(pass.cmd) || !pass.finish()) return false;
        PxU32 error=0;
        gathered=check(error);
        return gathered && (grouped || updateBounds(updates));
    }
    bool recordSweep(VkCommandBuffer cmd)
    {
        if(!gather(cmd) || !solver->simulation.integrator().sweep(cmd,time,work,control)) return false;
        const VkBufferCopy copy[]={{0,0,32},{68ull+8ull*time.n,32,24}};
        vkCmdCopyBuffer(cmd,control.handle,report.handle,2,copy);
        return true;
    }
    bool updateBounds(PxU32 frequency)
    {
        // cloth_refitBoundLaunch first expands the PGS root. Broad phase
        // applies the shape contact distance in a separate projection.
        PxBounds3 bounds=stepBounds;
        const float margin=float(PxMax(1u,frequency))*time.offset;
        if(!std::isfinite(margin)) return false;
        bounds.fattenFast(margin);
        return bounds.isValid() && state.element->update(bounds,time.offset);
    }
    SurfaceStatus status={};
    PxBounds3 stepBounds=PxBounds3::empty();
    bool gather(VkCommandBuffer cmd)
    {
        if(!initialized)
        {
            vkCmdFillBuffer(cmd,work.handle,0,work.size,0);
            vkCmdFillBuffer(cmd,control.handle,0,68,0);
        }
        else if(resetHistory)
        {
            vkCmdFillBuffer(cmd,work.handle,48ull*state.vertices,32ull*state.vertices,0);
            vkCmdFillBuffer(cmd,control.handle,0,68,0);
        }
        if(!state.transfer(cmd,work,mask&3u,true)) return false;
        if(mask&Field::eREST_POSITION)
        {
            const VkBufferCopy rest={0,80ull*state.vertices,16ull*state.vertices};
            vkCmdCopyBuffer(cmd,state.fields[2].handle,work.handle,1,&rest);
        }
        vkCmdUpdateBuffer(cmd,control.handle,24,4,&wake);
        return true;
    }
    bool check(PxU32& error)
    {
        const auto* data=static_cast<const PxU32*>(report.mapped);
        std::memcpy(&status,data,sizeof(status));
        error=status.error;
        stepBounds=PxBounds3(PxVec3(decode(data[8]),decode(data[9]),decode(data[10])),
                               PxVec3(decode(data[11]),decode(data[12]),decode(data[13])));
        if(error || !stepBounds.isValid() || stepBounds.isEmpty() || !std::isfinite(status.wake) || status.wake<0) return false;

        return true;
    }
    void publish()
    {
        solver->simulation.publish();
        wake=status.wake;
        state.bounds=stepBounds;
        if(!disableSleep && status.changed) state.completed=wake>0?SurfaceActor::Wake:SurfaceActor::Sleep;
        state.wakeDirty=false;
        auto& core=actor.getCore().getCore();
        core.dirtyFlags=Field::eNONE;
        core.dirty=false;
        initialized=true;
        resetHistory=false;
        rebuilt=false;
    }
    bool begin(VkCommandBuffer cmd,VolumeIsland* island)
    {
        return captureRigid() && (gathered || gather(cmd)) && solver->simulation.begin(actor,cmd,time,iterations,updates,filter,work,control,island);
    }
    bool step(VkCommandBuffer cmd,PxU32 i,VolumeIsland* island)
    {
        return solver->simulation.iterate(cmd,time,iterations,updates,substeps,control,i,island);
    }
    bool finish(VkCommandBuffer cmd)
    {
        if(!solver->simulation.integrator().finalize()) return false;
        const VkBufferCopy copy={0,0,56};
        vkCmdCopyBuffer(cmd,control.handle,report.handle,1,&copy);
#if PX_ENABLE_SIM_STATS
        solver->simulation.copyPeak(cmd,report.handle,56);
        const auto rigid=solver->simulation.rigidCounts();
        const VkBufferCopy rows={0,60,4};
        if(rigid) vkCmdCopyBuffer(cmd,rigid,report.handle,1,&rows);
        else vkCmdFillBuffer(cmd,report.handle,60,4,0);
#endif
        return true;
    }
    bool complete(PxU32& error)
    {
        if(!check(error)) return false;
        if(!pass.begin() || !state.transfer(pass.cmd,work,Field::ePOSITION_INVMASS|Field::eVELOCITY,false) ||
           !pass.finish()) return false;
        publish();
        return true;
    }
};

namespace {
void surfaceSync(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
struct SurfacePool final : PxUserAllocated
{
    SurfaceSelf collision;
    SurfaceLinks links;
    SurfaceParticles particles;
    Buffer work,control,report;
    explicit SurfacePool(Context& ctx):collision(ctx),links(ctx),particles(ctx) {}
    ~SurfacePool()
    {
        work.destroy(collision.device);
        control.destroy(collision.device);
        report.destroy(collision.device);
    }
};
}
struct SceneSurfaces::Group : PxUserAllocated
{
    // Retain per-actor solver state and bounds while the active pool shrinks.
    PxArray<Frame*> members,frames;
    ComputePass pass;
    SurfacePool* pool=nullptr;
    SceneParticles* systems=nullptr;
    PxU32 vertices=0,iterations=0,updates=0,substeps=0;
    bool tgs=false,restoreContacts=false;
    PxArray<PxU32> blocked;
    bool filters()
    {
        const PxU32 count=frames.size(),words=(count+31)/32;
        // Changing a pair status does not reset the adaptive collision
        // update schedule. The next scheduled update reads the new mask.
        PxMemZero(blocked.begin(),sizeof(PxU32)*blocked.size());
        for(PxU32 i=1;i<count;++i)
        {
            for(PxU32 j=0;j<i;++j)
            {
                const auto flags=femPairFlags(frames[i]->actor.getCore(),frames[j]->actor.getCore());
                if(!useFemContact(flags))
                {
                    blocked[words*i+(j>>5)]|=1u<<(j&31);
                    blocked[words*j+(i>>5)]|=1u<<(i&31);
                }
            }
        }
        return true;
    }
    float offset=0;
    explicit Group(Context& ctx):pass(ctx) {}
    ~Group()
    {
        PX_DELETE(pool);
        for(Frame* f:members) PX_DELETE(f);
    }
    bool init(const PxArray<PxDeformableSurface*>& actors,Frame*& single,Group* prior)
    {
        // Replacing the frame of a surviving cloth reloads the public wake
        // counter and discards its last adaptive query. Transfer ownership
        // only once all new allocations have succeeded.
        PxInlineArray<Frame**,8> keep;
        if(!pass.createCommands() || !members.resize(actors.size(),nullptr) ||
           !frames.reserve(actors.size()) || !keep.resize(actors.size(),nullptr)) return false;
        for(PxU32 i=0;i<actors.size();++i)
        {
            auto* actor=static_cast<NpDeformableSurface*>(actors[i]);
            if(&actor->vulkan().ctx!=&pass.ctx) return false;
            if(single && &single->actor==actor) keep[i]=&single;
            else if(prior && i<prior->members.size() && &prior->members[i]->actor==actor) keep[i]=&prior->members[i];
            else if(prior)
                for(auto& f:prior->members) if(&f->actor==actor) { keep[i]=&f; break; }
            if(keep[i]) continue;
            members[i]=PX_NEW(Frame)(*actor);
            if(!members[i] || !members[i]->init()) return false;
        }
        for(PxU32 i=0;i<actors.size();++i)
        {
            if(keep[i]) PxSwap(members[i],*keep[i]);
            members[i]->grouped=true;
        }
        return true;
    }
    // Vertex references remain local to each elastic solver. Rebase only
    // the immutable topology shared by the contact solver.
    bool build(SurfacePool& target,PxU32 capacity)
    {
        SurfaceTopology topology;
        PxU64 faceCount=0;
        for(auto* f:frames) faceCount+=f->solver->faces.size()/4;
        if(faceCount>PX_MAX_U32/4 || !topology.damping.resize(PxU32(4*faceCount)) ||
           !topology.contact.resize(2*vertices)) return false;
        for(auto* f:frames)
        {
            const Solver& solver=*f->solver;
            for(PxU32 i=0;i<solver.faces.size();i+=4)
            {
                PxU32* row=topology.damping.begin()+4*topology.triangles++;
                for(PxU32 k=0;k<3;++k) row[k]=f->base+solver.faces[i+k];
                row[3]=solver.faces[i+3];
            }
            std::memcpy(topology.contact.begin()+2*f->base,solver.contact.begin(),8ull*f->state.vertices);
        }
        Context& ctx=pass.ctx;
        if(!target.work.create(ctx,96ull*vertices,false) ||
           !target.control.create(ctx,68ull+12ull*vertices+48ull*frames.size()+4ull*blocked.size(),false,true) ||
           !target.report.create(ctx,16,true,false,true) || !pass.begin() ||
           !target.collision.build(pass.cmd,vertices,topology,capacity,target.control)) return false;
        for(PxU32 i=0;i<frames.size();++i)
        {
            const Frame& f=*frames[i];
            vkCmdFillBuffer(pass.cmd,target.control.handle,68ull+8ull*vertices+4ull*f.base,4ull*f.state.vertices,i);
        }
        if(!pass.finish()) return false;
        target.collision.complete();
        return true;
    }
    bool prepare(NpScene& scene,SceneSurfaces& owner,bool temporal,float dt)
    {
        vertices=0;
        bool changed=!pool;
        frames.clear();
        for(auto* f:members)
        {
            const bool previous=f->active;
            if(!f->select(scene,owner)) return false;
            if(f->active)
            {
                f->base=vertices;
                if(f->state.vertices>PX_MAX_U32-vertices) return false;
                vertices+=f->state.vertices;
                frames.pushBack(f);
            }
            changed|=previous!=f->active;
        }
        if(changed)
        {
            PX_DELETE(pool);
            pool=nullptr;
        }
        if(frames.empty()) { iterations=0; return true; }
        if(96ull*vertices>pass.ctx.properties.limits.maxStorageBufferRange) return false;
        const PxU64 words=((PxU64(frames.size())+31)/32)*frames.size();
        if(words>PX_MAX_U32 || !blocked.resize(PxU32(words),0)) return false;
        tgs=temporal;
        updates=substeps=iterations=0;
        offset=0;
        bool rebuild=!pool,reset=false,adaptive=false;
        bool share=false;
        if(!tgs && pool && members.size()==1 && !scene.getNbDeformableVolumes() &&
           scene.getFlags().isSet(PxSceneFlag::eENABLE_DIRECT_GPU_API) && scene.getNbPBDParticleSystems()==1)
        {
            PxPBDParticleSystem* partner=nullptr;
            if(scene.getPBDParticleSystems(&partner,1)==1)
            {
                const auto& state=static_cast<NpPBDParticleSystem*>(partner)->vulkan();
                share=!state.callback && state.bindings.size()!=0;
            }
        }
        for(auto* f:frames)
        {
            if(!f->prepare(scene,owner,tgs,dt,share)) return false;
            iterations=PxMax(iterations,f->iterations);
            substeps=PxMax(substeps,f->substeps);
            updates=PxMax(updates,f->updates);
            adaptive|=!f->updates;
            rebuild|=f->rebuilt;
            reset|=f->resetHistory;
            offset=PxMax(offset,f->time.offset);
        }
        if(adaptive) updates=0;
        if(!tgs && !owner.deferredSweep) for(auto* f:frames) if(!f->updateBounds(updates)) return false;
        if(rebuild)
        {
            SurfacePool* next=PX_NEW(SurfacePool)(pass.ctx);
            if(!next || !build(*next,scene.getGpuDynamicsConfig().maxDeformableSurfaceContacts))
            {
                PX_DELETE(next);
                return false;
            }
            PX_DELETE(pool);
            pool=next;
        }
        PxInlineArray<SurfaceSelf::Body,8> bodies;
        if(!bodies.reserve(frames.size())) return false;
        PxU32 first=0;
        for(auto* f:frames)
        {
            bodies.pushBack(SurfaceSelf::Body{&f->actor,f->base,first,f->state.filterRevision});
            first+=f->solver->faces.size()/4;
        }
        // A change in the active set rebases all candidate indices, but
        // must not reset the per-vertex TGS history of surviving actors.
        restoreContacts=changed && adaptive && tgs && !reset;
        if(!pool->collision.filters(bodies.begin(),frames.size(),reset)) return false;
        for(auto* f:frames)
        {
            if(tgs)
            {
                f->time.steps=iterations;
                if(adaptive) f->time.flags|=SurfaceTime::Adaptive;
            }
            if(!restoreContacts && (reset || rebuild)) f->resetHistory=true;
        }
        return true;
    }
    PxU64 info(PxU32 i) const { return 68ull+12ull*vertices+48ull*i; }
    void copy(VkCommandBuffer cmd,Frame& f,bool gather)
    {
        const PxU64 n=f.state.vertices;
        VkBufferCopy moves[5];
        for(PxU32 i=0;i<5;++i)
        {
            const PxU64 field=i==4?5:i;
            const PxU64 a=16ull*field*n,b=16ull*(field*vertices+f.base);
            moves[i]={gather?a:b,gather?b:a,16ull*n};
        }
        if(gather) vkCmdCopyBuffer(cmd,f.work.handle,pool->work.handle,5,moves);
        else vkCmdCopyBuffer(cmd,pool->work.handle,f.work.handle,3,moves);
    }
    bool begin(VkCommandBuffer cmd,VolumeIsland* island,SceneVolumes* volumes=nullptr)
    {
        if(!filters()) return false;
        if(volumes)
        {
            iterations=volumes->positionIterations();
            if(tgs) for(auto* f:frames) f->time.steps=iterations;
        }
        auto& collision=pool->collision;
        auto& control=pool->control;
        const float dt=frames[0]->time.dt/(tgs?float(iterations):1.f);
        vkCmdFillBuffer(cmd,control.handle,0,8,0);
        for(PxU32 k=0;k<blocked.size();)
        {
            const PxU32 words=PxMin(16384u,blocked.size()-k);
            vkCmdUpdateBuffer(cmd,control.handle,info(frames.size())+4ull*k,4ull*words,blocked.begin()+k);
            k+=words;
        }
        for(PxU32 i=0;i<frames.size();++i)
        {
            Frame& f=*frames[i];
            if(!f.captureRigid() || (!f.gathered && !f.gather(cmd)) || !f.solver->simulation.begin(f.actor,cmd,f.time,iterations,updates,f.filter,f.work,f.control,island))
                return false;
            const PxBounds3 b=f.initialized?f.state.bounds:
                static_cast<const PxTriangleMeshGeometry&>(f.actor.getShape()->getGeometry()).triangleMesh->getLocalBounds();
            struct Entry { float offset,filterSq; PxU32 edges,self; PxBounds3 bounds; };
            static_assert(sizeof(Entry)==40,"Surface entry");
            const Entry e={f.time.offset,f.filter*f.filter,f.solver->activeEdges,PxU32(f.collide),b};
            if(!std::isfinite(e.filterSq) || !b.isValid()) return false;
            vkCmdUpdateBuffer(cmd,control.handle,info(i),sizeof(e),&e);
        }
        if(!collision.prepare(cmd,pool->work,control,dt,offset,0)) return false;
        PxInlineArray<SurfaceLinks::Body,8> bodies;
        if(!bodies.reserve(frames.size())) return false;
        for(auto* f:frames) bodies.pushBack(SurfaceLinks::Body{&f->actor,f->base,f->solver->contact.begin()});
        auto& links=pool->links;
        if(!links.prepare(cmd,bodies.begin(),frames.size(),vertices,dt,pool->work,control)) return false;
        if(systems || (volumes && volumes->hasSurfaceContacts()))
        {
            surfaceSync(cmd);
            for(auto* f:frames) copy(cmd,*f,true);
        }
        if(systems && !systems->fem.empty() && !pool->particles.prepare(cmd,bodies.begin(),frames.size(),vertices,dt,pool->work,control,
                                                systems->fem.begin(),systems->fem.size())) return false;
        if(volumes && !volumes->beginSurface(cmd,island,bodies.begin(),frames.size(),vertices,dt,pool->work,control,systems))
            return false;
        return true;
    }
    bool step(VkCommandBuffer cmd,PxU32 i,VolumeIsland* island)
    {
        auto& collision=pool->collision;
        auto& control=pool->control;
        auto& links=pool->links;
        const PxU32 period=updates?1+(iterations-1)/updates:0;
        // All cloths share the refresh request. A single vertex can
        // invalidate the cached contacts for every participant.
        if(tgs || i==0)
        {
            if(tgs) for(auto* f:frames)
                if(!f->solver->simulation.integrator().advance(period && i%period==0)) return false;
            surfaceSync(cmd);
            vkCmdFillBuffer(cmd,control.handle,12,4,0);
            for(PxU32 j=0;j<frames.size();++j)
            {
                const VkBufferCopy request={12,info(j)+40,4};
                vkCmdCopyBuffer(cmd,frames[j]->control.handle,control.handle,1,&request);
                if(i==0)
                {
                    // Preserve per-actor row layouts. Only the first word
                    // of each indirect header participates in the total.
                    const VkBuffer count=frames[j]->solver->simulation.rigidCounts();
                    const VkBufferCopy rows={0,info(j)+44,4};
                    if(count) vkCmdCopyBuffer(cmd,count,control.handle,1,&rows);
                    else vkCmdFillBuffer(cmd,control.handle,rows.dstOffset,4,0);
                }
            }
            collision.requests(frames.size(),tgs,i==0);
            if(tgs)
            {
                for(auto* f:frames)
                {
                    const VkBufferCopy request={12,12,4};
                    vkCmdCopyBuffer(cmd,control.handle,f->control.handle,1,&request);
                }
                for(auto* f:frames)
                {
                    SurfaceMotion& m=f->solver->simulation.integrator();
                    if(!m.updateHistory() || !m.bounds(updates,f->control)) return false;
                }
            }
        }
        surfaceSync(cmd);
        for(auto* f:frames) copy(cmd,*f,true);
        // A lone surface with self collision disabled rejects every VT and
        // EE pair. Keep refresh, bounds checks and rigid-capacity accounting.
        const bool queryPairs=frames.size()!=1 || frames[0]->collide;
        if(restoreContacts && !i)
        {
            // The previous query positions are local to each frame.
            // Recreate the pool at those positions. A scheduled refresh
            // above has already moved them to this substep when needed.
            surfaceSync(cmd);
            const VkBufferCopy previous={48ull*vertices,0,16ull*vertices};
            vkCmdCopyBuffer(cmd,pool->work.handle,pool->work.handle,1,&previous);
            vkCmdFillBuffer(cmd,control.handle,12,4,1);
            vkCmdFillBuffer(cmd,control.handle,16,8,0);
            collision.update(queryPairs);
            surfaceSync(cmd);
            for(auto* f:frames)
            {
                const VkBufferCopy current={0,16ull*f->base,16ull*f->state.vertices};
                vkCmdCopyBuffer(cmd,f->work.handle,pool->work.handle,1,&current);
            }
            surfaceSync(cmd);
        }
        else if(tgs || i==0) collision.update(queryPairs);
        if(queryPairs && !collision.solve(substeps)) return false;
        surfaceSync(cmd);
        for(auto* f:frames) copy(cmd,*f,false);
        for(auto* f:frames) if(!f->solver->simulation.energy()) return false;
        if(links.active())
        {
            surfaceSync(cmd);
            for(auto* f:frames) copy(cmd,*f,true);
            links.project(cmd);
            for(auto* f:frames) copy(cmd,*f,false);
        }
        // A rigid driver can touch several surfaces. Count all its active
        // constraints before computing any response from the shared snapshot.
        const bool staged=systems && systems->hasLinks && island && island->hasLinks();
        if(island && !island->snapshot(true,staged)) return false;
        for(auto* f:frames) f->solver->simulation.countPins(cmd);
        bool applied=false;
        for(auto* f:frames) applied|=f->solver->simulation.solvePins(cmd);
        if(applied)
        {
            island->applyAnchors(staged);
            if(!island->snapshot(false,island->hasLinks())) return false;
        }
        for(auto* f:frames) f->solver->simulation.applyPins(cmd);
        if(island) island->apply(staged && !applied);
        if(systems && !systems->fem.empty() && pool->particles.active())
        {
            surfaceSync(cmd);
            for(auto* f:frames) copy(cmd,*f,true);
            if(!pool->particles.solve(cmd,i)) return false;
            for(auto* f:frames) copy(cmd,*f,false);
            surfaceSync(cmd);
        }
        if(tgs || i+1==iterations)
            for(auto* f:frames) if(!f->solver->simulation.dampStep()) return false;
        return true;
    }
    bool solveVolumes(VkCommandBuffer cmd,PxU32 index,SceneVolumes& volumes)
    {
        if(volumes.linked())
        {
            surfaceSync(cmd);
            for(auto* f:frames) copy(cmd,*f,true);
        }
        if(!volumes.solveSurface(index)) return false;
        if(volumes.linked())
        {
            for(auto* f:frames) copy(cmd,*f,false);
            surfaceSync(cmd);
        }
        return true;
    }
    bool finish(VkCommandBuffer cmd)
    {
        auto& control=pool->control;
        for(auto* f:frames)
        {
            if(!f->solver->simulation.integrator().finalize()) return false;
            const VkBufferCopy r={0,0,56};
            vkCmdCopyBuffer(cmd,f->control.handle,f->report.handle,1,&r);
        }
#if PX_ENABLE_SIM_STATS
        // Group control[1] already sums the rigid rows across all cloth actors.
        pool->collision.copyPeak(cmd,pool->report.handle,8);
        const VkBufferCopy particles={4,12,4};
        if(systems && !systems->fem.empty() && pool->particles.active())
            vkCmdCopyBuffer(cmd,pool->particles.counters(),pool->report.handle,1,&particles);
        else vkCmdFillBuffer(cmd,pool->report.handle,12,4,0);
#endif
        const VkBufferCopy errorCopy={0,0,8};
        vkCmdCopyBuffer(cmd,control.handle,pool->report.handle,1,&errorCopy);
        return true;
    }
    bool complete(PxU32& error,SceneVolumes* volumes)
    {
        if(volumes && !volumes->validate(error)) return false;
        auto& collision=pool->collision;
        pool->links.complete();
        std::memcpy(&error,pool->report.mapped,4);
        if(error) return false;
        // Do not publish any actor if a sibling reported a device error.
        for(auto* f:frames)
        {
            PxU32 reason=0;
            if(f->check(reason)) continue;
            if(reason!=SceneSurfaces::ContactOverflow) { error=reason; return false; }
            error=reason;
        }
        if(error) return false;
        if(systems && !systems->validateFem(error)) return false;
        ComputePass& out=systems?static_cast<ComputePass&>(*systems->stream):pass;
        if(!out.begin()) return false;
        if(volumes && !volumes->publish(out.cmd)) return false;
        for(auto* f:frames)
            if(!f->state.transfer(out.cmd,f->work,Field::ePOSITION_INVMASS|Field::eVELOCITY,false)) return false;
        if(systems && !systems->publishFem()) return false;
        if(!out.finish() || (systems && !systems->completeFem(error))) return false;
        systems=nullptr;
        collision.publish();
        if(volumes) volumes->commit();
        for(auto* f:frames) f->publish();
        return true;
    }
};
SceneSurfaces::~SceneSurfaces() { PX_DELETE(bridge); PX_DELETE(group); PX_DELETE(frame); }
void SceneSurfaces::remove(NpDeformableSurface& actor)
{
    deferredSweep=nullptr;
    if(group)
    {
        for(PxU32 i=0;i<group->members.size();++i)
        {
            if(&group->members[i]->actor!=&actor) continue;
            PX_DELETE(group->pool);
            group->pool=nullptr;
            group->frames.clear();
            PX_DELETE(group->members[i]);
            group->members.replaceWithLast(i);
            if(group->members.empty()) { PX_DELETE(group); group=nullptr; }
            break;
        }
    }
    if(frame && &frame->actor==&actor) { PX_DELETE(frame); frame=nullptr; }
}
bool SceneSurfaces::capture(NpScene& scene,NpDeformableSurface& actor,bool tgs,float dt,bool dynamicBodies)
{
    deferredSweep=nullptr;
    dynamic=dynamicBodies;
    auto& state=actor.vulkan();
    if(!state.vertices || state.initialized!=PxU32(Field::eALL))
        return reject("initialize and mark all three arrays before the first simulation.");
    // SDK 5.9.1 preserves eKINEMATIC and eUSE_ANISOTROPIC_MODEL in the
    // actor flags. Neither selects a different FEM cloth kernel or motion.
    const PxU32 count=scene.getNbDeformableSurfaces();
    if(count>1 || group || !state.links.empty() || scene.getNbDeformableVolumes() || scene.getNbPBDParticleSystems())
    {
        PxArray<PxDeformableSurface*> actors;
        if(!actors.resize(count) || scene.getDeformableSurfaces(actors.begin(),count)!=count) return false;
        for(auto* a:actors)
        {
            auto& item=*static_cast<NpDeformableSurface*>(a);
            if(item.vulkan().initialized!=PxU32(Field::eALL)) return reject("invalid grouped surface.");
        }
        if(!group || group->members.size()!=count)
        {
            Group* next=PX_NEW(Group)(state.ctx);
            if(!next || !next->init(actors,frame,group)) { PX_DELETE(next); return false; }
            PX_DELETE(frame);
            frame=nullptr;
            PX_DELETE(group);
            group=next;
        }
        return group->prepare(scene,*this,tgs,dt);
    }
    if(!frame)
    {
        frame=PX_NEW(Frame)(actor);
        if(!frame || !frame->init())
        {
            PX_DELETE(frame);
            frame=nullptr;
            return reject("could not allocate surface simulation resources.");
        }
    }
    return &frame->actor==&actor && frame->select(scene,*this) &&
           (!frame->active || frame->prepare(scene,*this,tgs,dt));
}
bool SceneSurfaces::recordSweep(VkCommandBuffer cmd)
{
    return deferredSweep && deferredSweep->recordSweep(cmd);
}
bool SceneSurfaces::finishSweep()
{
    auto* f=deferredSweep;
    deferredSweep=nullptr;
    PxU32 error=0;
    f->gathered=f->check(error);
    return f->gathered && f->updateBounds(group->updates);
}
bool SceneSurfaces::active() const
{
    return group?!group->frames.empty():(frame && frame->active);
}
bool SceneSurfaces::recordFields(VkCommandBuffer cmd)
{
    if(!recorded) recorded=atlas.recordAtlas(cmd);
    return recorded;
}
PxU32 SceneSurfaces::positionIterations() const
{
    return group?group->iterations:(frame && frame->active?frame->iterations:0);
}
bool SceneSurfaces::couple(TgsBodies& solver,PxU32 positions,PxU32 velocities,bool forces,SceneVolumes* volumes,
                           SceneParticles* particles,bool standalone,SceneArticulations* trees,
                           const Buffer* prescribedStatus,PxU32 nodes,bool frictionEveryIteration)
{
    if((prescribedStatus && !trees) || (trees && standalone)) return false;
    if((!hasDynamics() && !standalone) || (particles && !group) || pending() || positions<positionIterations() || positions>255) return false;
    if(volumes && (!group || !volumes->configureRigidIterations(positions,velocities))) return false;
    coupledVolumes=volumes;
    coupledParticles=particles;
    if(group) group->systems=particles;
    if(!standalone)
    {
        if(!bridge) bridge=PX_NEW(VolumeIsland)(solver.ctx);
        if(!bridge || !bridge->prepare(solver,trees,prescribedStatus,nodes)) return false;
    }
    activeBridge=standalone?nullptr:bridge;
    // Cloth shares the largest position count, and never adds velocity iterations.
    auto configure=[positions](Frame& item){
        item.iterations=positions;
        if(item.time.flags&SurfaceTime::Tgs) item.time.steps=positions;
    };
    if(group)
    {
        group->iterations=positions;
        for(auto* f:group->frames) configure(*f);
    }
    else configure(*frame);
    recorded=false;
    target=solver.cmd;
    if(!(group?group->begin(target,activeBridge,volumes):frame->begin(target,activeBridge))) return false;
    if(standalone)
    {
        for(PxU32 i=0;i<positions+velocities;++i) if(!iterate(i)) return false;
        return finishIterations();
    }
    if(prescribedStatus) return trees->recordStandalone(solver.cmd,positions,velocities,frictionEveryIteration,this);
    return solver.solveContactIsland(positions,velocities,forces,trees?trees->iterations():nullptr,this);
}
bool SceneSurfaces::iterate(PxU32 index)
{
    // Particle, cloth and volume share one articulation velocity snapshot.
    // Cloth only runs on position iterations. The first active FEM pass
    // propagates the accumulated particle and FEM impulses together.
    const bool clothStep=index<positionIterations();
    const bool staged=coupledParticles && coupledParticles->hasLinks && activeBridge && activeBridge->hasLinks() &&
                      (clothStep || (coupledVolumes && coupledVolumes->exchangesRigid()));
    if(coupledParticles && !coupledParticles->projectFem(index,staged)) return false;
    if(clothStep &&
       !(group?group->step(target,index,activeBridge):frame->step(target,index,activeBridge))) return false;
    if(coupledVolumes && !group->solveVolumes(target,index,*coupledVolumes)) return false;
    if(coupledParticles) coupledParticles->applyFem();
    return true;
}
bool SceneSurfaces::finishIterations()
{
    if(coupledVolumes && !coupledVolumes->finishSurface()) return false;
    if(coupledParticles && !coupledParticles->finishFem()) return false;
    coupledParticles=nullptr;
    return group?group->finish(target):frame->finish(target);
}
bool SceneSurfaces::run(PxU32& error,SceneVolumes* volumes)
{
    if(pending())
    {
        volumes=coupledVolumes;
        coupledVolumes=nullptr;
    }
    if(volumes && !group) return false;
    // Coupled frames were recorded into the rigid command buffer. Its fence
    // must signal before reading a report or exposing any new surface state.
    if(!pending())
    {
        recorded=false;
        ComputePass& pass=group?group->pass:frame->pass;
        if(!pass.begin()) return false;
        const VkCommandBuffer cmd=pass.cmd;
        if(!(group?group->begin(cmd,nullptr,volumes):frame->begin(cmd,nullptr))) return false;
        const PxU32 iterations=volumes?volumes->totalIterations():positionIterations();
        for(PxU32 i=0;i<iterations;++i)
        {
            if(i<positionIterations() && !(group?group->step(cmd,i,nullptr):frame->step(cmd,i,nullptr))) return false;
            // The mixed projection also runs during the velocity iterations.
            if(volumes && !group->solveVolumes(cmd,i,*volumes)) return false;
        }
        if(volumes && !volumes->finishSurface()) return false;
        if(!(group?group->finish(cmd):frame->finish(cmd)) || !pass.finish()) return false;
    }
    target=VK_NULL_HANDLE;
#if PX_ENABLE_SIM_STATS
    // Read only after the shared fence, before overflow discards the pool.
    // Independent limits share a configuration value, so use max, not sum.
    if(group)
    {
        const auto* demand=static_cast<const PxU32*>(group->pool->report.mapped);
        peakContacts=PxMax(peakContacts,PxMax(demand[1],PxMax(demand[2],demand[3])));
        if(volumes) peakContacts=PxMax(peakContacts,volumes->surfaceContactCount());
    }
    else
    {
        const auto* demand=static_cast<const PxU32*>(frame->report.mapped);
        peakContacts=PxMax(peakContacts,PxMax(demand[14],demand[15]));
    }
#endif
    const bool ok=group?group->complete(error,volumes):frame->complete(error);
    if(ok && recorded) atlas.publishAtlas();
    if(!ok && error==SceneSurfaces::ContactOverflow)
    {
        // A fresh capture gathers the original public arrays and rebuilds contact history.
        PX_DELETE(group);
        group=nullptr;
        PX_DELETE(frame);
        frame=nullptr;
    }
    return ok;
}
} }
