// SPDX-License-Identifier: Apache-2.0
#include "SceneSurfaces.h"
#include "SurfaceSimulation.h"
#include "DeformableMaterials.h"
#include "NpDeformableSurface.h"
#include "NpScene.h"
#include "NpShape.h"
#include "ScGpuActorSim.h"
#include "PxsSimpleIslandManager.h"
#include "GuTriangleMesh.h"
#include "geometry/PxTriangleMeshGeometry.h"
#include <cstring>
#include <cmath>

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
    bool flatten=false;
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
void SurfaceActor::leave()
{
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
    PxU32 substeps=0;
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
               report.create(state.ctx,56,true,false,true) && control.create(state.ctx,68ull+8ull*state.vertices,false,true);
    }
    bool plan(NpScene& scene,PxShape& shape,bool flatten,bool self)
    {
        const PxU32 count=shape.getNbMaterials();
        const PxU32 capacity=self?scene.getGpuDynamicsConfig().maxDeformableSurfaceContacts:0;
        if(self && !capacity) return false;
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
        }
        if(solver && solver->capacity==capacity && solver->flatten==flatten && solver->materials.size()==count &&
           !std::memcmp(solver->materials.begin(),values.begin(),count*sizeof(SurfaceMaterial))) return true;
        const auto* mesh=static_cast<const PxTriangleMeshGeometry&>(shape.getGeometry()).triangleMesh;
        SurfaceTopology topology;
        if(!mesh || mesh->getNbVertices()!=state.vertices ||
           !topology.cook(static_cast<const Gu::TriangleMesh&>(*mesh),values.begin(),count,flatten)) return false;
        Solver* next=PX_NEW(Solver)(state.ctx);
        if(!next || !pass.begin() || !next->simulation.build(pass.cmd,state.vertices,topology,capacity,control) || !pass.finish())
        {
            PX_DELETE(next);
            return false;
        }
        next->simulation.complete();
        next->materials.swap(values);
        next->flatten=flatten;
        next->capacity=capacity;
        resetHistory=true;
        PX_DELETE(solver);
        solver=next;
        return true;
    }
    bool prepare(NpScene& scene,bool tgs,float dt)
    {
        const auto& core=actor.getCore().getCore();
        PxShape& shape=*actor.getShape();
        const bool self=!(core.bodyFlags&PxDeformableBodyFlag::eDISABLE_SELF_COLLISION);
        if(!plan(scene,shape,core.surfaceFlags.isSet(PxDeformableSurfaceFlag::eENABLE_FLATTENING),self))
            return reject("failed to build topology or resolve scene material bindings.");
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
        return iterations && dt>0 && std::isfinite(dt);
    }
    bool run(PxU32& error)
    {
        if(state.sleeping() && !resetHistory && !disableSleep && !state.wakeDirty && !mask) return true;
        if(!pass.begin()) return false;
        const VkCommandBuffer cmd=pass.cmd;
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
        if(!solver->simulation.record(cmd,time,iterations,updates,substeps,filter,work,control)) return false;
        const VkBufferCopy copy={0,0,56};
        vkCmdCopyBuffer(cmd,control.handle,report.handle,1,&copy);
        if(!pass.finish()) return false;

        const auto* data=static_cast<const PxU32*>(report.mapped);
        SurfaceStatus status;
        std::memcpy(&status,data,sizeof(status));
        error=status.error;
        const PxBounds3 bounds(PxVec3(decode(data[8]),decode(data[9]),decode(data[10])),
                               PxVec3(decode(data[11]),decode(data[12]),decode(data[13])));
        if(error || !bounds.isValid() || bounds.isEmpty() || !std::isfinite(status.wake) || status.wake<0) return false;

        // Publish only after all device stages succeeded. Rest positions
        // remain in their original public allocation, untouched by the solve.
        if(!pass.begin() || !state.transfer(pass.cmd,work,Field::ePOSITION_INVMASS|Field::eVELOCITY,false) ||
           !pass.finish()) return false;
        wake=status.wake;
        state.bounds=bounds;
        if(!disableSleep && status.changed) state.completed=wake>0?SurfaceActor::Wake:SurfaceActor::Sleep;
        state.wakeDirty=false;
        auto& core=actor.getCore().getCore();
        core.dirtyFlags=Field::eNONE;
        core.dirty=false;
        initialized=true;
        resetHistory=false;
        return true;
    }
};

SceneSurfaces::~SceneSurfaces() { PX_DELETE(frame); }
void SceneSurfaces::remove(NpDeformableSurface& actor)
{
    if(frame && &frame->actor==&actor) { PX_DELETE(frame); frame=nullptr; }
}
bool SceneSurfaces::capture(NpScene& scene,NpDeformableSurface& actor,bool tgs,float dt)
{
    auto& state=actor.vulkan();
    if(!state.vertices || state.initialized!=PxU32(Field::eALL))
        return reject("initialize and mark all three arrays before the first simulation.");
    const auto& core=actor.getCore().getCore();
    if(core.bodyFlags&PxDeformableBodyFlag::eKINEMATIC || core.surfaceFlags&PxDeformableSurfaceFlag::eUSE_ANISOTROPIC_MODEL)
        return reject("kinematic or anisotropic surface simulation is not connected.");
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
    return &frame->actor==&actor && frame->prepare(scene,tgs,dt);
}
bool SceneSurfaces::run(PxU32& error) { return frame && frame->run(error); }
} }
