// SPDX-License-Identifier: Apache-2.0
#include "SceneSurfaces.h"
#include "SceneSDF.h"
#include "SurfaceSimulation.h"
#include "SurfaceLinks.h"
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
    PxArray<PxU32> faces;
    PxArray<float> contact;
    PxU32 activeEdges=0;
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
    bool grouped=false,rebuilt=false,collide=false;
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
        if(grouped)
        {
            if(!next->faces.resize(4*topology.triangles)) { PX_DELETE(next); return false; }
            std::memcpy(next->faces.begin(),topology.damping.begin(),16ull*topology.triangles);
            for(PxU32 j=0;j<topology.triangles;++j)
                next->activeEdges+=PxU32(next->faces[4*j+3]!=0);
            rebuilt=true;
        }
        next->contact.swap(topology.contact);
        next->materials.swap(values);
        next->flatten=flatten;
        next->capacity=capacity;
        resetHistory=true;
        PX_DELETE(solver);
        solver=next;
        return true;
    }
    bool prepare(NpScene& scene,SceneSurfaces& owner,bool tgs,float dt)
    {
        const auto& core=actor.getCore().getCore();
        PxShape& shape=*actor.getShape();
        const bool self=!(core.bodyFlags&PxDeformableBodyFlag::eDISABLE_SELF_COLLISION);
        if(collide!=self) resetHistory=true;
        collide=self;
        if(!plan(scene,shape,core.surfaceFlags.isSet(PxDeformableSurfaceFlag::eENABLE_FLATTENING),self))
            return reject("failed to build topology or resolve scene material bindings.");
        if(!solver->simulation.capture(scene,owner,actor,solver->contact,solver->materials)) return reject("surface rigid contacts unavailable.");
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
        return iterations && dt>0 && std::isfinite(dt);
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
    bool run(PxU32& error)
    {
        if(state.sleeping() && !resetHistory && !disableSleep && !state.wakeDirty && !mask) return true;
        if(!pass.begin() || !gather(pass.cmd) ||
           !solver->simulation.record(actor,pass.cmd,time,iterations,updates,substeps,filter,work,control)) return false;
        const VkBufferCopy copy={0,0,56};
        vkCmdCopyBuffer(pass.cmd,control.handle,report.handle,1,&copy);
        if(!pass.finish() || !check(error)) return false;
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
    Buffer work,control,report;
    explicit SurfacePool(Context& ctx):collision(ctx),links(ctx) {}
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
    PxArray<Frame*> frames;
    ComputePass pass;
    SurfacePool* pool=nullptr;
    PxU32 vertices=0,iterations=0,updates=0,substeps=0;
    bool tgs=false;
    PxArray<PxU32> blocked;
    bool filters(NpScene& scene)
    {
        const PxU32 count=frames.size(),words=(count+31)/32;
        PxArray<PxU32> bits;
        if(PxU64(words)*count>PX_MAX_U32 || !bits.resize(words*count,0)) return false;
        auto shader=scene.getFilterShader();
        // The simulation filter shader is an application callback on the host.
        // Only its pair mask is uploaded. All geometric tests run on the GPU.
        const auto attributes=PxFilterObjectType::eDEFORMABLE_SURFACE;
        if(!shader) return false;
        for(PxU32 i=1;i<count;++i)
        {
            const PxFilterData data=frames[i]->actor.getShape()->getSimulationFilterData();
            for(PxU32 j=0;j<i;++j)
            {
                PxPairFlags flags;
                const PxFilterFlags result=shader(attributes,data,attributes,
                    frames[j]->actor.getShape()->getSimulationFilterData(),flags,
                    scene.getFilterShaderData(),scene.getFilterShaderDataSize());
                if(result & (PxFilterFlag::eCALLBACK | PxFilterFlag::eNOTIFY)) return reject("surface pair callbacks are not connected.");
                if(!(result & (PxFilterFlag::eSUPPRESS | PxFilterFlag::eKILL)) && flags && flags!=PxPairFlag::eCONTACT_DEFAULT)
                    return reject("unsupported surface pair flags.");
                if((result & (PxFilterFlag::eSUPPRESS | PxFilterFlag::eKILL)) || !flags)
                {
                    bits[words*i+(j>>5)]|=1u<<(j&31);
                    bits[words*j+(i>>5)]|=1u<<(i&31);
                }
            }
        }
        if(blocked.size()!=bits.size() || std::memcmp(blocked.begin(),bits.begin(),4ull*bits.size()))
        {
            blocked.swap(bits);
            for(auto* f:frames) f->resetHistory=true;
        }
        return true;
    }
    float offset=0;
    explicit Group(Context& ctx):pass(ctx) {}
    ~Group()
    {
        PX_DELETE(pool);
        for(Frame* f:frames) PX_DELETE(f);
    }
    bool init(const PxArray<PxDeformableSurface*>& actors)
    {
        if(!pass.createCommands() || !frames.reserve(actors.size())) return false;
        for(auto* actor:actors)
        {
            Frame* f=PX_NEW(Frame)(*static_cast<NpDeformableSurface*>(actor));
            if(!f) return false;
            frames.pushBack(f);
            f->grouped=true;
            f->base=vertices;
            if(!f->init() || &f->state.ctx!=&pass.ctx || f->state.vertices>PX_MAX_U32-vertices) return false;
            vertices+=f->state.vertices;
        }
        return 96ull*vertices<=pass.ctx.properties.limits.maxStorageBufferRange;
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
           !target.report.create(ctx,4,true,false,true) || !pass.begin() ||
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
        if(!filters(scene)) return false;
        tgs=temporal;
        updates=substeps=iterations=0;
        offset=0;
        bool rebuild=!pool,reset=false,adaptive=false;
        for(auto* f:frames)
        {
            if(!f->prepare(scene,owner,tgs,dt)) return false;
            iterations=PxMax(iterations,f->iterations);
            substeps=PxMax(substeps,f->substeps);
            updates=PxMax(updates,f->updates);
            adaptive|=!f->updates;
            rebuild|=f->rebuilt;
            reset|=f->resetHistory;
            offset=PxMax(offset,f->time.offset);
        }
        if(adaptive) updates=0;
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
        if(!pool->collision.filters(bodies.begin(),frames.size(),reset)) return false;
        for(auto* f:frames)
        {
            if(tgs)
            {
                f->time.steps=iterations;
                if(adaptive) f->time.flags|=SurfaceTime::Adaptive;
            }
            if(reset || rebuild) f->resetHistory=true;
        }
        return true;
    }
    PxU64 info(PxU32 i) const { return 68ull+12ull*vertices+48ull*i; }
    void copy(Frame& f,bool gather)
    {
        const PxU64 n=f.state.vertices;
        VkBufferCopy moves[5];
        for(PxU32 i=0;i<5;++i)
        {
            const PxU64 field=i==4?5:i;
            const PxU64 a=16ull*field*n,b=16ull*(field*vertices+f.base);
            moves[i]={gather?a:b,gather?b:a,16ull*n};
        }
        if(gather) vkCmdCopyBuffer(pass.cmd,f.work.handle,pool->work.handle,5,moves);
        else vkCmdCopyBuffer(pass.cmd,pool->work.handle,f.work.handle,3,moves);
    }
    bool run(PxU32& error)
    {
        if(!pass.begin()) return false;
        const VkCommandBuffer cmd=pass.cmd;
        auto& collision=pool->collision;
        auto& control=pool->control;
        const float dt=frames[0]->time.dt/(tgs?float(iterations):1.f);
        const PxU32 period=updates?1+(iterations-1)/updates:0;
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
            if(!f.gather(cmd) || !f.solver->simulation.begin(f.actor,cmd,f.time,iterations,updates,f.filter,f.work,f.control))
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
        for(auto* f:frames) bodies.pushBack(SurfaceLinks::Body{&f->actor,f->base});
        auto& links=pool->links;
        if(!links.prepare(cmd,bodies.begin(),frames.size(),vertices,dt,pool->work,control)) return false;
        for(PxU32 i=0;i<iterations;++i)
        {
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
            for(auto* f:frames) copy(*f,true);
            if(tgs || i==0) collision.update();
            if(!collision.solve(substeps)) return false;
            surfaceSync(cmd);
            for(auto* f:frames) copy(*f,false);
            for(auto* f:frames) if(!f->solver->simulation.energy()) return false;
            if(links.active())
            {
                surfaceSync(cmd);
                for(auto* f:frames) copy(*f,true);
                links.project(cmd);
                for(auto* f:frames) copy(*f,false);
            }
            for(auto* f:frames) f->solver->simulation.pinStep(cmd);
            if(tgs || i+1==iterations)
                for(auto* f:frames) if(!f->solver->simulation.dampStep()) return false;
        }
        for(auto* f:frames)
        {
            if(!f->solver->simulation.integrator().finalize()) return false;
            const VkBufferCopy r={0,0,56};
            vkCmdCopyBuffer(cmd,f->control.handle,f->report.handle,1,&r);
        }
        const VkBufferCopy errorCopy={0,0,4};
        vkCmdCopyBuffer(cmd,control.handle,pool->report.handle,1,&errorCopy);
        if(!pass.finish()) return false;
        links.complete();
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
        if(!pass.begin()) return false;
        for(auto* f:frames)
            if(!f->state.transfer(pass.cmd,f->work,Field::ePOSITION_INVMASS|Field::eVELOCITY,false)) return false;
        if(!pass.finish()) return false;
        collision.publish();
        for(auto* f:frames) f->publish();
        return true;
    }
};
SceneSurfaces::~SceneSurfaces() { PX_DELETE(group); PX_DELETE(frame); }
void SceneSurfaces::remove(NpDeformableSurface& actor)
{
    PX_DELETE(group);
    group=nullptr;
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
    const PxU32 count=scene.getNbDeformableSurfaces();
    if(count>1 || group || !state.links.empty())
    {
        PxArray<PxDeformableSurface*> actors;
        if(!actors.resize(count) || scene.getDeformableSurfaces(actors.begin(),count)!=count) return false;
        for(auto* a:actors)
        {
            auto& item=*static_cast<NpDeformableSurface*>(a);
            const auto& c=item.getCore().getCore();
            if(item.vulkan().initialized!=PxU32(Field::eALL) || c.bodyFlags&PxDeformableBodyFlag::eKINEMATIC ||
               c.surfaceFlags&PxDeformableSurfaceFlag::eUSE_ANISOTROPIC_MODEL) return reject("invalid grouped surface.");
        }
        if(!group || group->frames.size()!=count)
        {
            Group* next=PX_NEW(Group)(state.ctx);
            if(!next || !next->init(actors)) { PX_DELETE(next); return false; }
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
    return &frame->actor==&actor && frame->prepare(scene,*this,tgs,dt);
}
bool SceneSurfaces::recordFields(VkCommandBuffer cmd)
{
    if(!recorded) recorded=atlas.recordAtlas(cmd);
    return recorded;
}
bool SceneSurfaces::run(PxU32& error)
{
    recorded=false;
    const bool ok=group?group->run(error):(frame && frame->run(error));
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
