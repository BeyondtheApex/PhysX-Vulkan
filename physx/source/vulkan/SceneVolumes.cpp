// SPDX-License-Identifier: Apache-2.0
#include "SceneVolumes.h"
#include "SceneVolumeContacts.h"
#include "VolumeTree.h"
#include "GuBV32.h"
#include "NpDeformableVolume.h"
#include "NpScene.h"
#include "NpShape.h"
#include "ScGpuActorSim.h"
#include "PxsSimpleIslandManager.h"
#include "lowleveldynamics/shared/DyCpuGpuBiasCoefficient.h"
#include "foundation/PxInlineArray.h"
#include <cstring>
#include <initializer_list>

namespace physx { namespace vk {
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
    Buffer input,upload,state,next,work,report;
    PxInlineArray<VolumePlan::Material,4> cached;
    bool needsUpload=true;
    VolumeTime time={};
    PxU32 pos=0,vel=0,mask=0;
    float wake=0;
    bool initialized=false,prepared=false,disableSleep=false;

    explicit Frame(NpDeformableVolume& a):actor(a),pass(a.vulkan().ctx),stress(a.vulkan().ctx),tree(a.vulkan().ctx),
        contacts(a.vulkan().ctx) {}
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
               work.create(ctx,schedule.workBytes(l)+32,false) && report.create(ctx,64,true,false,true);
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

    bool record(NpScene& scene,bool tgs,bool forces,float dt)
    {
        prepared=false;
        const auto& core=actor.getCore().getCore();
        pos=core.solverIterationCounts&255;
        vel=core.solverIterationCounts>>8;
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
        if(!pass.begin()) return false;
        const auto cmd=pass.cmd;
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
           !contacts.record(pass,tree,stress,next,work,actor.vulkan().streams.get(Field::eREST_POSITION_INVMASS),time)) return false;
        for(PxU32 i=0;i<pos;++i)
            if((tgs && !pass.step()) || !pass.solveElastic() || !contacts.solve(pass,i==0)) return false;
        for(PxU32 i=0;i<vel;++i) if(!pass.solveElastic(true) || !contacts.solve(pass,false)) return false;
        prepared=pass.finalize() && stress.evaluate(l) && pass.report(work,next,report);
        return prepared;
    }

    bool advance(PxU32& error)
    {
        if(!prepared) return true;
        prepared=false;
        if(!pass.finish()) return false;
        tree.complete();
        contacts.complete();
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
        // The private candidate becomes the persistent state only after
        // every validation has succeeded. No extra commit kernel is needed.
        if(!pass.begin() || !actor.vulkan().streams.publish(pass.cmd,next,plan.layout())) return false;
        stress.publish(pass.cmd);
        if(!pass.finish()) return false;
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
        return true;
    }
};

SceneVolumes::~SceneVolumes() { PX_DELETE(frame); }
void SceneVolumes::remove(NpDeformableVolume& actor)
{
    if(frame && &frame->actor==&actor)
    {
        if(frame->initialized) actor.getCore().getCore().dirtyFlags=Field::eALL;
        PX_DELETE(frame);
    }
}

bool SceneVolumes::capture(NpScene& scene,NpDeformableVolume& actor,bool tgs,bool substeps,float dt)
{
    auto& state=actor.vulkan();
    const auto& core=actor.getCore().getCore();
    if(!frame && PxU32(core.dirtyFlags)!=PxU32(Field::eALL))
        return reject("initialize and mark all four device arrays before the first step.");
    if(frame && &frame->actor!=&actor) return reject("stale volume registration.");
    if(frame && !frame->disableSleep && state.sleeping() && !state.wakeDirty) return true;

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
        if(!frame || !frame->init(scene,materials.begin(),count))
        {
            PX_DELETE(frame);
            return reject("cannot prepare cooked volume geometry or allocate device state.");
        }
    }
    else if(!frame->refresh(materials.begin(),count)) return reject("invalid material update.");
    if(!frame->stress.prepare(actor,materials.begin(),count,frame->needsUpload))
        return reject("cannot prepare stress output. Check GPU collision topology, material indices, memory and material parameters.");
    if(!frame->contacts.prepare(actor,frame->tree,materials.begin(),count,frame->needsUpload,
                                scene.getGpuDynamicsConfig().maxDeformableVolumeContacts))
        return reject("cannot prepare self collision geometry, material bindings or contact buffers.");
    return frame->record(scene,tgs,substeps,dt) || reject("cannot record motion and elasticity dispatches.");
}

bool SceneVolumes::run(PxU32& error)
{
    return !frame || frame->advance(error);
}
} }
