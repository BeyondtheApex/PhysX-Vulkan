// SPDX-License-Identifier: Apache-2.0
#include "NpScene.h"
#include "NpCheck.h"
#include "NpArticulationLink.h"
#include "SceneArticulationRead.h"
#include "SceneArticulationUpdate.h"
#include "SceneArticulationWrite.h"
#include "SceneDynamics.h"
#include "SceneShapes.h"
#include "ScArticulationSim.h"
#include "ScArticulationCore.h"
#include "ScBodySim.h"
#include "ScShapeSim.h"
#include "DyArticulationJointCore.h"

namespace physx { namespace vk {
namespace {
struct UpdateTransaction
{
    SceneShapes& shapes;
    bool submitted=false;
    bool deferred=false;
    ~UpdateTransaction() { if(!deferred) shapes.finishWrite(submitted,false); }
};
void updateBarrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    constexpr auto all=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT;
    vkCmdPipelineBarrier(cmd,all,all,0,1,&b,0,nullptr,0,nullptr);
}
}

SceneArticulationUpdate::~SceneArticulationUpdate()
{
    for(auto* slot:slots) PX_DELETE(slot);
    wait();
    matrices.destroy(device);
    localPacket.destroy(device);
}

void SceneArticulationUpdate::retireAll()
{
    for(auto* slot:slots) slot->wait();
    wait();
}

bool SceneArticulationUpdate::waitForState()
{
    for(auto* slot:slots) if(!slot->wait()) return false;
    return wait();
}

bool SceneArticulationUpdate::init()
{
    static_assert(sizeof(Params)==68 && PxArticulationGPUAPIComputeType::eARTICULATION_COMS_ROOT_FRAME==6 && PxArticulationJointType::eSPHERICAL==4,"Kinematics ABI");
    static const PxU32 code[]={
#include "SceneArticulationUpdate.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4,&stateSet);
}

// Match the SceneShapes direct-write layout. Each link is also a
// transaction slot, claimed only if its tree is selected on device.
bool SceneArticulationUpdate::pack(const SceneArticulationRead& registry,SceneShapes& shapes,const Params& p,bool queued)
{
    if(p.operation && !registry.mass.valid()) return false;
    if((!p.automatic || registry.state) && (!registry.frames.valid() || !registry.joints.valid())) return false;
    auto* words=static_cast<PxU32*>(packet.mapped);
    PxMemZero(words,16*size_t(p.output));
    PxU32 first=0;
    for(PxU32 id=0;id<p.capacity;++id)
    {
        const auto& e=registry.objects[id];
        if(!e.owner || (p.automatic && !e.kinematic) || (queued && !e.published)) continue;
        auto& d=e.owner->getArticulationData();
        const PxU32 n=d.getLinkCount();
        auto* head=words+4*(p.trees+id);
        head[0]=first;
        head[1]=n;
        head[3]=e.kinematic;
        const bool deviceOnly=registry.state && e.published;
        for(PxU32 j=0;j<n;++j)
        {
            const auto& link=d.getLink(j);
            const auto& c=*link.bodyCore;
            const auto* frame=p.automatic?nullptr:registry.frames.find(&c);
            const auto& local=frame?frame->local:c.getBody2Actor();
            const auto& world=frame?frame->world:c.body2World;
            const PxU32 i=first+j;
            if((e.kinematic || (queued && registry.hasPendingMotion())) &&
               !shapes.collect(e.owner->getBodies()[j]->getLowLevelBody(),i)) return false;
            auto* out=words+4*(p.output+8*i);
            if(deviceOnly)
            {
                auto* route=words+4*(1+i);
                route[1]=1+e.deviceBase+12*j;
                // Root has no inbound joint. Its zero route lets the
                // gather stage write the header without racing readers.
                route[2]=j?e.deviceBase+12*n:0;
                route[3]=id;
            }
            else
            {
                PxMemCopy(out,&world.q,16);
                PxMemCopy(out+4,&world.p,12);
                PxMemCopy(out+8,&local.q,16);
                PxMemCopy(out+12,&local.p,12);
                PxMemCopy(out+16,&c.angularVelocity,12);
                PxMemCopy(out+20,&c.linearVelocity,12);
            }
            const auto* prior=p.operation?registry.mass.find(&c):nullptr;
            if(p.operation) PxMemCopy(out+24,prior?&prior->inverse:&c.inverseMass,4);
            if(p.operation==2 || p.operation==3) PxMemCopy(out+28,prior?&prior->inertia:&c.inverseInertia,12);
            if(!j)
            {
                // Base changes also change the number of columns written.
                // Direct queries keep the published layout until upload.
                const bool fixed=e.published && !p.automatic?e.fixedBase:
                    e.owner->getCore().getCore().flags.isSet(PxArticulationFlag::eFIX_BASE);
                out[25]=fixed?0:6;
                out[26]=d.getDofs();
                continue;
            }
            const auto& joint=d.getJointData(j);
            if(link.parent>=j || !link.inboundJoint || joint.nbDof>3 ||
               joint.jointOffset>d.getDofs() || joint.nbDof>d.getDofs()-joint.jointOffset) return false;
            const auto& core=*link.inboundJoint;
            auto* src=words+4*(p.input+8*i);
            PxMemZero(src,128);
            src[0]=first+link.parent;
            src[1]=joint.nbDof;
            src[2]=core.jointType;
            src[3]=joint.jointOffset;
            const auto* old=p.automatic && !deviceOnly?nullptr:registry.joints.find(&c);
            const auto& parent=old?old->parent:core.parentPose;
            const auto& child=old?old->child:core.childPose;
            PxMemCopy(src+4,&parent.p,12);
            PxMemCopy(src+8,&parent.q,16);
            PxMemCopy(src+12,&child.p,12);
            PxMemCopy(src+16,&child.q,16);
            for(PxU32 k=0;k<joint.nbDof;++k)
            {
                if(core.dofIds[k]>=6) return false;
                src[20+k]=core.dofIds[k];
                // 5.9.1 inverse dynamics indexes this array by local DOF.
                if(p.operation==3) PxMemCopy(src+7+8*k,old?&old->maximum[k]:&core.maxJointVelocity[k],4);
                if(!deviceOnly)
                {
                    PxMemCopy(src+24+k,d.getJointPositions()+joint.jointOffset+k,4);
                    PxMemCopy(src+28+k,d.getJointVelocities()+joint.jointOffset+k,4);
                }
            }
        }
        first+=n;
    }
    return first==p.trees-1;
}

void SceneArticulationUpdate::publish(NpScene& scene,SceneArticulationRead& registry,const Params& p,
                                      const SceneShapeCache* snapshot)
{
    const auto* words=static_cast<const PxU32*>(packet.mapped);
    registry.needsUpdate=false;
    for(PxU32 id=0;id<p.capacity;++id)
    {
        auto& e=registry.objects[id];
        const auto* head=words+4*(p.trees+id);
        if(!head[2] || (!head[3] && p.operation!=3) || (snapshot && !e.published))
        {
            if(e.kinematic) registry.needsUpdate=true;
            continue;
        }
        e.kinematic=0;
        auto& d=e.owner->getArticulationData();
        const bool deviceOnly=registry.state && e.published;
        for(PxU32 j=0;j<head[1];++j)
        {
            auto& sim=*e.owner->getBodies()[j];
            auto& c=*d.getLink(j).bodyCore;
            const PxU32 i=head[0]+j;
            const auto* out=words+4*(p.output+8*i);
            const bool moved=deviceOnly?head[3] && (!p.automatic || (head[3]&1)):words[4*(1+i)]!=0;
            if(moved)
            {
                if(!deviceOnly)
                {
                    PxTransform world;
                    PxMemCopy(&world.q,out,16);
                    PxMemCopy(&world.p,out+4,12);
                    sim.getBodyCore().setBody2World(p.automatic?world:registry.publishWorld(c,world));
                }
                auto& actor=*static_cast<NpArticulationLink*>(sim.getPxActor());
                actor.getShapeManager().markActorForSQUpdate(scene.getSQAPI(),actor);
                if(!snapshot) publishWrittenShapes(scene.getScScene(),sim);
                else for(PxU32 k=0;k<sim.getNbElements();++k)
                {
                    // Retired or edited elements have lost their cache entry.
                    // Never clear their dirty bit using the old transform.
                    const auto& shape=*static_cast<const Sc::ShapeSim*>(sim.getElements()[k]);
                    const PxU32 index=snapshot->find(shape.getElementID());
                    if(index!=PX_MAX_U32 && snapshot->result(index).updated)
                        publishWrittenShape(scene.getScScene(),shape,snapshot->result(index));
                }
            }
            if(!p.automatic && !deviceOnly)
            {
                PxMemCopy(&c.angularVelocity,out+16,12);
                PxMemCopy(&c.linearVelocity,out+20,12);
                d.getMotionVelocity(j)=Cm::SpatialVectorF(c.angularVelocity,c.linearVelocity);
                if(!head[3]) continue;
                const Cm::SpatialVectorF zero{PxVec3(PxZero),PxVec3(PxZero)};
                d.getMotionAcceleration(j)=zero;
                d.getLinkIncomingJointForces()[j]=zero;
            }
        }
        if(deviceOnly) continue;
        if(!p.automatic && head[3] && d.getDofs()) PxMemZero(d.getJointAccelerations(),4*d.getDofs());
        d.setDataDirty(true);
    }
}

// A propagation shares the ordered write queue. Its private shape packet
// survives until the fence. It owns no SDK actor, link or shape pointers.
struct SceneArticulationWrite::Propagation : PxUserAllocated
{
    SceneShapeCache cache;
    SceneShapes shapes;
    SceneArticulationUpdate pass;
    SceneArticulationUpdate::Params params={};
    NpScene* scene=nullptr;
    SceneShapes* destination=nullptr;
    explicit Propagation(Context& context) : shapes(context,cache),pass(context) {}
};

SceneArticulationWrite::~SceneArticulationWrite()
{
    abandon();
    wait();
    if(propagation) propagation->cache.destroy(device);
    PX_DELETE(propagation);
}

VkResult SceneArticulationWrite::pollRetirement() const
{
    const VkResult state=SceneReadPass::pollRetirement();
    return state==VK_SUCCESS && propagation ? propagation->pass.pollRetirement() : state;
}

void SceneArticulationWrite::abandon()
{
    if(propagation) propagation->scene=nullptr;
}

void SceneArticulationWrite::invalidate(PxU32 id)
{
    if(propagation) propagation->shapes.invalidate(id);
}

bool SceneArticulationWrite::propagate(NpScene& scene,SceneArticulationRead& registry,SceneShapes& destination,
                                        const PxVulkanArticulationCompute& r)
{
    if(!registry.state || !registry.state->handle || r.completionStatus || !r.signal ||
       r.statusOffset==VK_WHOLE_SIZE) return false;
    if(!propagation) propagation=PX_NEW(Propagation)(ctx);
    if(!propagation) return false;
    auto& q=*propagation;
    // A reused slot may contain a displaced scene cache. The new
    // transaction must never inherit results from that snapshot.
    q.cache.published=false;
    if(!q.pass.record(scene,registry,q.shapes,&r,true,&q.params)) return false;
    q.scene=&scene;
    q.destination=&destination;
    deferred=&registry;
    dirty=0;
    ++registry.pendingMotion;
    return true;
}

bool SceneArticulationWrite::retirePropagation()
{
    auto& q=*propagation;
    if(!q.pass.wait()) return false;
    auto* scene=q.scene;
    q.scene=nullptr;
    const auto* status=static_cast<const PxU32*>(q.pass.packet.mapped);
    const bool success=scene && !status[0] && !status[1] && !status[2];
    q.shapes.finishWrite(true,success);
    if(success)
    {
        const bool haveResults=q.cache.published;
        if(haveResults) q.destination->exchangeOutput(q.cache);
        const auto& snapshot=haveResults?q.destination->output():q.cache;
        q.pass.publish(*scene,*deferred,q.params,&snapshot);
    }
    return true;
}

bool SceneArticulationUpdate::submit(NpScene& scene,SceneArticulationRead& registry,SceneShapes& shapes,
                                     const PxVulkanArticulationCompute* request)
{
    return record(scene,registry,shapes,request,false);
}

bool SceneArticulationUpdate::enqueue(NpScene& scene,SceneArticulationRead& registry,SceneShapes& shapes,
                                      const PxVulkanArticulationCompute& request)
{
    using Op=PxArticulationGPUAPIComputeType;
    if(registry.needsUpdate || request.completionStatus || !request.signal ||
       request.statusOffset==VK_WHOLE_SIZE || request.type==Op::eUPDATE_KINEMATIC) return false;
    // Coriolis publishes link velocities. A device-selected set can only
    // commit asynchronously if every selectable tree owns resident rows.
    if(request.type==Op::eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION &&
       (!registry.state || !registry.state->handle)) return false;
    // A previous submission can be waiting for work from the caller.
    // Reclaim only completed slots and release surplus storage after bursts.
    SceneArticulationUpdate* pass=nullptr;
    for(PxU32 i=slots.size();i>0;--i)
    {
        auto* slot=slots[i-1];
        const VkResult state=slot->pollRetirement();
        if(state==VK_NOT_READY) continue;
        if(!check(state,"query articulation update fence")) return false;
        if(!pass) pass=slot;
        else
        {
            slots.replaceWithLast(i-1);
            PX_DELETE(slot);
        }
    }
    if(!pass)
    {
        pass=PX_NEW(SceneArticulationUpdate)(ctx);
        if(!pass) return false;
        if(!slots.pushBack(pass)) { PX_DELETE(pass); return false; }
    }
    return pass->record(scene,registry,shapes,&request,true);
}

bool SceneArticulationUpdate::record(NpScene& scene,SceneArticulationRead& registry,SceneShapes& shapes,
                                     const PxVulkanArticulationCompute* request,bool asynchronous,Params* queued)
{
    if(!request && !registry.needsUpdate) return true;
    const PxU32 limit=ctx.properties.limits.maxStorageBufferRange;
    Params p={};
    p.capacity=registry.objects.size();
    p.status=PX_MAX_U32;
    p.automatic=request?0u:1u;
    VkSemaphore before=VK_NULL_HANDLE,after=VK_NULL_HANDLE;
    Buffer indices,data;
    bool columns=false;
    if(request)
    {
        const auto& r=*request;
        p.operation=PxU32(r.type);
        if(p.operation>7 || !r.count || !r.indices ||
           r.indexBytes>limit || (r.indexOffset&3) || r.indexOffset>r.indexBytes ||
           r.count>(r.indexBytes-r.indexOffset)/4 ||
           (r.signal && (r.wait==r.signal || r.statusOffset==VK_WHOLE_SIZE))) return false;
        if(p.operation)
        {
            columns=p.operation<=4 || p.operation==7;
            const auto& limits=registry.counts();
            const PxU64 cols=PxU64(limits.maxDofs)+6;
            const PxU64 available=limit/4/r.count;
            PxU64 span=3;
            if(p.operation==1)
            {
                if(limits.maxLinks>available/6/cols) return false;
                span=6*PxU64(limits.maxLinks)*cols;
            }
            else if(p.operation==2 || p.operation==7)
            {
                if(cols>available/cols) return false;
                span=cols*cols+(p.operation==7?7*cols+6:0);
            }
            else if(p.operation==3 || p.operation==4)
            {
                span=cols;
                // The GPU context samples scene gravity when the solver
                // runs. Only a scene with no uploaded state uses the SDK value.
                const auto& gravity=registry.generation?registry.uploadedGravity:scene.getScScene().getGravity();
                p.gx=gravity.x;
                p.gy=gravity.y;
                p.gz=gravity.z;
            }
            if(span>available) return false;
            const PxU64 bytes=PxU64(r.count)*span*4;
            if(!r.data || r.data==r.indices || r.dataBytes>limit || (r.dataOffset&3) ||
               r.dataOffset>r.dataBytes || bytes>r.dataBytes-r.dataOffset ||
               (r.statusOffset>=r.dataOffset && r.statusOffset<r.dataOffset+bytes)) return false;
            if(columns) p.results=PxU32(p.operation==7?cols:span);
            p.destination=PxU32(r.dataOffset/4);
            data.handle=r.data;
            data.size=r.dataBytes;
        }
        if(r.statusOffset!=VK_WHOLE_SIZE)
        {
            if(!r.data || r.data==r.indices || r.dataBytes>limit || (r.statusOffset&3) ||
               r.statusOffset>r.dataBytes || r.dataBytes-r.statusOffset<4) return false;
            p.status=PxU32(r.statusOffset/4);
            data.handle=r.data;
            data.size=r.dataBytes;
        }
        indices.handle=r.indices;
        indices.size=r.indexBytes;
        p.indices=PxU32(r.indexOffset/4);
        p.count=r.count;
        before=r.wait;
        after=r.signal;
    }
    else p.count=p.capacity;
    PxU64 links=0;
    for(const auto& e:registry.objects)
        if(e.owner && (!p.automatic || e.kinematic) && (!queued || e.published))
        {
            if(asynchronous && p.operation==3 && !e.published) return false;
            links+=e.owner->getNbBodies();
        }
    if(queued && !links) return false;
    if(!request && !links) { registry.needsUpdate=false; return true; }
    const PxU64 rows=1+17*links+p.capacity+(p.operation && !columns?p.count:0);
    if(rows>limit/16 || !wait() || (!pipeline && !init()) || !reserve(PxU32(rows*4),0)) return false;
    p.trees=1+PxU32(links);
    p.output=p.trees+p.capacity;
    p.input=p.output+8*PxU32(links);
    if(columns)
    {
        const VkDeviceSize stride=p.operation==7?6*(p.results+1):p.results;
        const VkDeviceSize bytes=VkDeviceSize(p.count)*stride*4;
        if(bytes>matrices.size)
        {
            Buffer next;
            if(!next.create(ctx,PxMin<VkDeviceSize>(limit,bytes+bytes/2),false))
            {
                next.destroy(device);
                return false;
            }
            matrices.destroy(device);
            matrices=next;
        }
    }
    else p.results=p.input+8*PxU32(links);
    UpdateTransaction tx{shapes};
    const bool motion=registry.needsUpdate || queued;
    if(motion) shapes.beginWrite();
    const bool deviceState=registry.state && registry.state->handle && links;
    const VkDeviceSize packetBytes=16*rows;
    if(deviceState && localPacket.size<packetBytes)
    {
        Buffer next;
        if(!next.create(ctx,PxMin<VkDeviceSize>(limit,packetBytes+packetBytes/2),false))
        {
            next.destroy(device);
            return false;
        }
        localPacket.destroy(device);
        localPacket=next;
    }
    if(!pack(registry,shapes,p,queued!=nullptr) || !begin()) return false;
    const auto& work=deviceState?localPacket:packet;
    const Buffer* bindings[]={indices.handle?&indices:&work,data.handle?&data:&work,&work,
                             matrices.handle?&matrices:&work};
    updateBindings(bindings,4);
    if(deviceState)
    {
        // Host input contains topology, properties and routing. The
        // dynamic rows are gathered, processed and committed on device.
        const VkBufferCopy upload={0,0,packetBytes};
        vkCmdCopyBuffer(cmd,packet.handle,work.handle,1,&upload);
        bindings[3]=registry.state;
        updateBindings(bindings,4,stateSet);
    }
    auto transfer=[&](PxU32 stage)
    {
        Params x=p;
        x.stage=stage;
        const PxU32 blocks=(PxU32(links)+63)/64;
        const PxU32 y=(blocks+65534)/65535;
        x.width=64*((blocks+y-1)/y);
        bind(cmd,stateSet);
        vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(x),&x);
        vkCmdDispatch(cmd,x.width/64,y,1);
        updateBarrier(cmd);
    };
    const PxU32 groups=(p.count+63)/64,height=(groups+65534)/65535,width=(groups+height-1)/height;
    p.width=64*width;
    updateBarrier(cmd);
    if(deviceState) transfer(3);
    bind();
    vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(cmd,width,height,1);
    updateBarrier(cmd);
    if(motion)
    {
        if(!shapes.record(cmd,work,PxU32(links),0,p.output,work.handle)) return false;
        updateBarrier(cmd);
    }
    if(p.operation==2)
    {
        // Pairs of unrelated branches have no mass coupling.
        vkCmdFillBuffer(cmd,matrices.handle,0,VkDeviceSize(p.count)*p.results*4,0);
        updateBarrier(cmd);
    }
    if(p.operation)
    {
        p.stage=1;
        const PxU32 rowsY=(p.count+65534)/65535;
        p.groups=(p.count+rowsY-1)/rowsY;
        bind();
        vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(cmd,p.groups,rowsY,1);
        updateBarrier(cmd);
    }
    if(p.status!=PX_MAX_U32 || p.operation)
    {
        p.stage=2;
        bind();
        vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        if(columns) vkCmdDispatch(cmd,p.groups,(p.count+65534)/65535,1);
        else vkCmdDispatch(cmd,p.operation?width:1,p.operation?height:1,1);
        updateBarrier(cmd);
    }
    // Stage 4 checks the same transaction status as stage 2. Queue order
    // exposes the committed velocities to dependent reads, without copying
    // claims or link motion to the host for a clean, resident request.
    const bool publishState=motion || p.operation==3;
    if(deviceState && publishState) transfer(4);
    if(asynchronous && !queued) return submitRead(before,after);
    if(deviceState)
    {
        // Download transaction status and per-tree claims, never the
        // link motion of a published tree. A new tree may still use its
        // SDK seed before its first successful simulation.
        auto copyRows=[&](PxU32 first,PxU32 count)
        {
            const VkBufferCopy region={16ull*first,16ull*first,16ull*count};
            vkCmdCopyBuffer(cmd,work.handle,packet.handle,1,&region);
        };
        copyRows(0,1);
        if(publishState)
        {
            copyRows(p.trees,p.capacity);
            const PxU32* words=static_cast<const PxU32*>(packet.mapped);
            for(PxU32 id=0;!queued && id<p.capacity;++id)
            {
                const auto& e=registry.objects[id];
                if(!e.owner || e.published || (p.automatic && !e.kinematic)) continue;
                const auto* head=words+4*(p.trees+id);
                copyRows(1+head[0],head[1]);
                copyRows(p.output+8*head[0],8*head[1]);
            }
        }
        updateBarrier(cmd);
    }
    if(queued)
    {
        *queued=p;
        tx.deferred=submitRead(before,after);
        return tx.deferred;
    }
    if(!submitAndWait(before,after)) return false;
    tx.submitted=true;
    const auto* words=static_cast<const PxU32*>(packet.mapped);
    const PxU32 status=words[0] | words[2] | (words[1]?1u<<27:0u);
    if(request && request->completionStatus) *request->completionStatus=status;
    if(status) return false;
    if(registry.needsUpdate) shapes.finishWrite(true,true);
    if(registry.needsUpdate || p.operation==3) publish(scene,registry,p);
    return true;
}
} }

bool physx::PxComputeVulkanArticulationData(PxScene& scene,PxVulkanContext& context,const PxVulkanArticulationCompute& request)
{
    if(request.completionStatus) *request.completionStatus=PX_MAX_U32;
    auto& np=static_cast<NpScene&>(scene);
    NP_WRITE_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.isAPIWriteForbidden() ||
       !np.vulkanAccessReady()) return false;
    return vk::updateArticulations(*sc.getDynamicsContext(),np,&context,&request);
}

namespace physx {
static bool submitArticulationCompute(PxScene& scene,PxVulkanContext& context,const PxVulkanArticulationCompute& request,
                                      bool propagate)
{
    auto& np=static_cast<NpScene&>(scene);
    NP_WRITE_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.isAPIWriteForbidden() ||
       !np.vulkanAccessReady()) return false;
    return vk::enqueueArticulationCompute(*sc.getDynamicsContext(),np,context,request,propagate);
}

bool PxSubmitVulkanArticulationData(PxScene& scene,PxVulkanContext& context,const PxVulkanArticulationCompute& request)
{
    return submitArticulationCompute(scene,context,request,false);
}

bool PxSubmitVulkanArticulationUpdateAndCompute(PxScene& scene,PxVulkanContext& context,
                                               const PxVulkanArticulationCompute& request)
{
    return submitArticulationCompute(scene,context,request,true);
}
}
