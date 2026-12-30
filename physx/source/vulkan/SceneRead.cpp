// SPDX-License-Identifier: Apache-2.0
#include "NpScene.h"
#include "NpRigidDynamic.h"
#include "SceneRead.h"
#include "PxVulkanDevice.h"
#include "SubmissionWait.h"
#include "SceneAccess.h"
#include "SceneBodies.h"
#include "SceneDynamics.h"
#include <cstring>

namespace physx { namespace vk {
namespace {
constexpr VkPipelineStageFlags all=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT;
constexpr VkPipelineStageFlags compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
void order(VkCommandBuffer cmd,VkPipelineStageFlags before,VkPipelineStageFlags after)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(cmd,before,after,0,1,&b,0,nullptr,0,nullptr);
}

}

bool SceneReadSlot::init()
{
    static_assert(sizeof(Params)==52 && sizeof(PxTransform)==28 && sizeof(PxVec3)==12,"Vulkan read layout");
    static const PxU32 code[]={
#include "SceneRead.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4);
}

SceneReadPass::~SceneReadPass()
{
    wait();
    packet.destroy(device);
}

bool SceneReadPass::wait()
{
    if(!pending) return true;
    const bool success=waitForSubmission(device,fence,"wait for scene read");
    pending=false;
    return success;
}

bool SceneReadPass::reserve(PxU32 required,PxU32 keep)
{
    const VkDeviceSize bytes=VkDeviceSize(required)*4;
    if(bytes<=packet.size) return true;
    const VkDeviceSize limit=ctx.properties.limits.maxStorageBufferRange;
    Buffer next;
    if(bytes>limit || !next.create(ctx,PxMin(limit,PxMax<VkDeviceSize>(256,bytes+bytes/2)),true,false,true))
    {
        next.destroy(device);
        return false;
    }
    if(keep) PxMemCopy(next.mapped,packet.mapped,size_t(keep)*4);
    packet.destroy(device);
    packet=next;
    return true;
}

// Keep application indices and all gathers on the device. The sparse node
// table is independent of the application's selection. One means use the
// solver, zero means no actor. Larger values point to raw SDK edits. In
// particular a body can be added asleep and never have had a solver slot.
bool SceneReadSlot::snapshot(const NpScene& scene,const SceneBodies& bodies,const Params& p,bool reportsReady)
{
    const PxU32 limit=ctx.properties.limits.maxStorageBufferRange/4;
    if(p.nodes>=limit || !reserve(p.nodes+1,0)) return false;
    PxU32 used=p.nodes+1;
    auto* words=static_cast<PxU32*>(packet.mapped);
    PxMemZero(words,used*sizeof(PxU32));
    const auto& actors=scene.getVulkanDynamics();
    const auto& accels=scene.getRigidDynamicsAccelerations();
    const bool wantAccel=p.offsets[3]!=PX_MAX_U32 || p.offsets[4]!=PX_MAX_U32;
    if(wantAccel && accels.size()!=actors.size()) return false;
    for(PxU32 i=0;i<actors.size();++i)
    {
        const auto& core=actors[i]->getCore();
        if(!core.getSim()) continue;
        const PxU32 node=core.getInternalIslandNodeIndex().index();
        if(node>=p.nodes || words[1+node]) return false;
        if(bodies.deviceMotion() && bodies.hasBody(node) && !(core.getFlags()&PxRigidBodyFlag::eKINEMATIC))
        {
            words[1+node]=1;
            continue;
        }
        const auto* b=!bodies.deviceMotion() && bodies.hasBody(node) ? &bodies.body(node) : nullptr;
        const auto& world=core.getBody2World();
        const auto& local=core.getBody2Actor();
        const auto* direct=bodies.readKinematic(node);
        const auto& lin=direct && (direct->mask&1)?direct->linear:core.getLinearVelocity();
        const auto& ang=direct && (direct->mask&2)?direct->angular:core.getAngularVelocity();
        PxU32 mask=0;
        if(!(bodies.deviceMotion() && bodies.hasBody(node)) && p.offsets[0]!=PX_MAX_U32 && (!b || std::memcmp(&world.q,&b->rotation,16) ||
           std::memcmp(&world.p,&b->position,12) || std::memcmp(&local.q,&b->actorRotation,16) ||
           std::memcmp(&local.p,&b->actorPositionImpulse,12))) mask|=1;
        const bool deviceVelocity=bodies.deviceMotion() && bodies.hasBody(node) && !bodies.needsReset(node);
        if(p.offsets[1]!=PX_MAX_U32 && !deviceVelocity && (!b || std::memcmp(&lin,&b->linearMass,12))) mask|=2;
        if(p.offsets[2]!=PX_MAX_U32 && !deviceVelocity && (!b || std::memcmp(&ang,&b->angularClamp,12))) mask|=4;
        if(wantAccel && (!reportsReady || accels[i].mVulkanSolverNode!=node || !bodies.activeReport(node)))
        {
            if(p.offsets[3]!=PX_MAX_U32) mask|=8;
            if(p.offsets[4]!=PX_MAX_U32) mask|=16;
        }
        if(!mask) { words[1+node]=1; continue; }
        const auto* sample=accels.size()>i && accels[i].mVulkanSolverNode==PX_MAX_U32?bodies.directTransition(node):nullptr;
        PxU32 size=1+14*(mask&1);
        for(PxU32 bits=mask>>1;bits;bits&=bits-1) size+=3;
        if((mask&24) && sample && sample->inverseDt) { mask|=32; ++size; }
        if(size>limit-used || !reserve(used+size,used)) return false;
        words=static_cast<PxU32*>(packet.mapped);
        words[1+node]=used;
        PxU32* out=words+used;
        used+=size;
        *out++=mask | (bodies.hasWriteMask(node)?64u:0u);
        if(mask&1)
        {
            PxMemCopy(out,&world,28);
            PxMemCopy(out+7,&local,28);
            out+=14;
        }
        if(mask&2) { PxMemCopy(out,&lin,12); out+=3; }
        if(mask&4) { PxMemCopy(out,&ang,12); out+=3; }
        if(mask&24)
        {
            if(mask&32) PxMemCopy(out++,&sample->inverseDt,4);
            const PxVec3 zero(0);
            const bool resident=bodies.deviceMotion() && bodies.hasBody(node);
            if(mask&8) { PxMemCopy(out,sample?&sample->linear:resident?&zero:&accels[i].mLinAccel,12); out+=3; }
            if(mask&16) PxMemCopy(out,sample?&sample->angular:resident?&zero:&accels[i].mAngAccel,12);
        }
    }
    return true;
}

bool SceneRead::submit(const NpScene& scene,const SceneBodies& bodies,const PxVulkanRigidRead& r,
                       bool reportsReady,PxU32 nodes,SceneReadBatch* batch)
{
    if(!validRequest(r,ctx.properties.limits.maxStorageBufferRange,scene.getFlagsFast() & PxSceneFlag::eENABLE_BODY_ACCELERATIONS))
        return false;
    // Reuse the ordinary slot after the next solve drains earlier readers.
    // Split only blocking requests racing the same step's publication.
    const bool asynchronous=r.signal || (batch && batch->asynchronous);
    auto* slot=!asynchronous && published ? blocking.acquire() : acquire();
    if(!slot || !slot->record(scene,bodies,r,reportsReady,nodes,batch)) return false;
    if(asynchronous) published=true;
    return true;
}

bool SceneReadSlot::record(const NpScene& scene,const SceneBodies& bodies,const PxVulkanRigidRead& r,
                           bool reportsReady,PxU32 nodes,SceneReadBatch* batch)
{
    // With contacts the last producer owns the fence. A standalone
    // rigid batch records and retires on this slot, like a blocking read.
    VkCommandBuffer* deferred=batch && batch->contacts ? &batch->commands[0] : nullptr;
    Params p={};
    p.nodes=nodes;
    p.resident=bodies.nodeCapacity();
    p.count=r.count;
    p.indices=PxU32(r.indexOffset/4);
    for(PxU32 i=0;i<5;++i) p.offsets[i]=r.offsets[i]==VK_WHOLE_SIZE ? PX_MAX_U32 : PxU32(r.offsets[i]/4);
    p.status=r.statusOffset==VK_WHOLE_SIZE ? PX_MAX_U32 : PxU32(r.statusOffset/4);
    // For a complete resident table the gather uses only device rows.
    // Acceleration may need the CPU's kinematic transition history.
    if(p.offsets[3]==PX_MAX_U32 && p.offsets[4]==PX_MAX_U32 &&
       nodes==scene.getVulkanDynamics().size() && bodies.denseResident(nodes))
    {
        if(r.signal || deferred || (batch && batch->asynchronous))
            return submitMotion(bodies.scene(),r,nodes,false,batch);
        p.dense=1;
        if(!reserve(1,0)) return false;
        *static_cast<PxU32*>(packet.mapped)=0;
    }
    else if(!snapshot(scene,bodies,p,reportsReady)) return false;
    if((!pipeline && !init()) || !begin()) return false;
    Buffer indices,data;
    indices.handle=r.indices;
    indices.size=r.indexBytes;
    data.handle=r.data;
    data.size=r.dataBytes;
    const Buffer* bindings[]={p.resident ? &bodies.scene() : &indices,&indices,&data,&packet};
    updateBindings(bindings,4);
    bind();
    const PxU32 groups=(p.count+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
    p.rowSize=width*128;
    order(cmd,all,compute);
    for(;p.stage<2;++p.stage)
    {
        vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(cmd,width,height,1);
        order(cmd,compute,p.stage ? all : compute);
    }
    if(deferred) return deferRead(*deferred);
    if(batch) return submitRead(VK_NULL_HANDLE,VK_NULL_HANDLE,batch) && (batch->asynchronous || wait());
    return finishRead(r.wait,r.signal);
}

// The read and write queues use distinct slots and scratch storage.
// Context::Program shares one compiled motion pipeline between both.
template<class R>
bool SceneRigidPass::Motion::record(const Buffer& resident,const R& r,PxU32 nodes,bool writing,SceneReadBatch* batch)
{
    struct Params
    {
        PxU32 nodes,count,indices,pose,linear,angular,status,rowSize,stage,writing;
    };
    static_assert(sizeof(Params)==40,"resident motion layout");
    static const PxU32 code[]={
#include "SceneMotion.inl"
    };
    if(!pipeline && !create(code,sizeof(code),sizeof(Params),4)) return false;
    // One status word, plus one bit per node for queued writes. Transpose
    // tiles to spread consecutive IDs across 128 independent atomic words.
    const PxU32 claims=writing ? PxMin(nodes,((nodes+4095u)/4096u)*128u) : 0;
    const VkDeviceSize bytes=4*(VkDeviceSize(claims)+1);
    if(bytes>packet.size)
    {
        packet.destroy(device);
        if(!packet.create(ctx,bytes,false)) return false;
    }
    if(!begin()) return false;
    Buffer indices,data;
    indices.handle=r.indices;
    indices.size=r.indexBytes;
    data.handle=r.data;
    data.size=r.dataBytes;
    const Buffer* bindings[]={&resident,&indices,&data,&packet};
    updateBindings(bindings,4);
    bind();
    const PxU32 groups=(r.count+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
    auto offset=[](VkDeviceSize v) { return v==VK_WHOLE_SIZE ? PX_MAX_U32 : PxU32(v/4); };
    Params p={nodes,r.count,offset(r.indexOffset),offset(r.offsets[0]),offset(r.offsets[1]),
              offset(r.offsets[2]),offset(r.statusOffset),width*128,0,PxU32(writing)};
    order(cmd,all,VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkCmdFillBuffer(cmd,packet.handle,0,bytes,0);
    order(cmd,all,compute);
    for(;p.stage<2;++p.stage)
    {
        vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(cmd,width,height,1);
        order(cmd,compute,p.stage ? all : compute);
    }
    if(batch && batch->contacts) return deferRead(batch->commands[0]);
    return submitRead(r.wait,r.signal,batch);
}

template bool SceneRigidPass::Motion::record(const Buffer&,const PxVulkanRigidWrite&,PxU32,bool,SceneReadBatch*);

// The batch owns no pending work until the contact command commits it.
// The scene stays locked through submission and the final fence wait.
bool SceneReadPass::deferRead(VkCommandBuffer& target)
{
    if(!check(vkEndCommandBuffer(cmd),"end deferred scene read")) return false;
    target=cmd;
    return true;
}

bool SceneReadPass::submitRead(VkSemaphore before,VkSemaphore after,SceneReadBatch* batch)
{
    if(!check(vkEndCommandBuffer(cmd),"end scene read") ||
       !check(vkResetFences(device,1,&fence),"reset scene read fence")) return false;
    const VkPipelineStageFlags waitStages[]={VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
    VkSubmitInfo info={};
    info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
    if(batch) batch->commands[batch->contacts ? 1 : 0]=cmd;
    info.commandBufferCount=batch ? batch->count : 1;
    info.pCommandBuffers=batch ? batch->commands : &cmd;
    VkCommandBuffer ordered[7];
    if(batch && batch->prefix)
    {
        ordered[0]=batch->prefix;
        std::memcpy(ordered+1,batch->commands,batch->count*sizeof(VkCommandBuffer));
        info.pCommandBuffers=ordered;
        ++info.commandBufferCount;
    }
    info.waitSemaphoreCount=batch ? batch->waitCount : (before ? 1u : 0u);
    info.pWaitSemaphores=batch ? batch->waits : &before;
    info.pWaitDstStageMask=waitStages;
    info.signalSemaphoreCount=after ? 1u : 0u;
    info.pSignalSemaphores=&after;
    const uint64_t binaryValues[2]={};
    VkTimelineSemaphoreSubmitInfo points={};
    if(batch && batch->timeline)
    {
        points.sType=VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        points.waitSemaphoreValueCount=info.waitSemaphoreCount;
        points.pWaitSemaphoreValues=binaryValues;
        points.signalSemaphoreValueCount=1;
        points.pSignalSemaphoreValues=&batch->value;
        info.pNext=&points;
        info.signalSemaphoreCount=1;
        info.pSignalSemaphores=&batch->timeline;
    }
    if(!check(ctx.submit(info,fence),"submit scene read")) return false;
    pending=true;
    return true;
}

bool SceneReadPass::finishRead(VkSemaphore before,VkSemaphore after)
{
    return submitRead(before,after) && (after || (wait() && *static_cast<const PxU32*>(packet.mapped)==0));
}
} }

physx::PxVulkanContext* physx::PxGetVulkanSceneContext(PxScene& scene)
{
    auto& np=static_cast<NpScene&>(scene);
    NP_READ_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    return sc.isUsingVulkanDynamics() ? &vk::dynamicsDevice(*sc.getDynamicsContext()) : nullptr;
}

bool physx::PxGetVulkanRigidDynamicData(PxScene& scene,PxVulkanContext& context,const PxVulkanRigidRead& request)
{
    auto& np=static_cast<NpScene&>(scene);
    NP_WRITE_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.isAPIWriteForbidden() ||
       !np.vulkanAccessReady()) return false;
    return vk::readDynamics(*sc.getDynamicsContext(),np,context,request);
}

bool physx::PxReadVulkanScene(PxScene& scene,PxVulkanContext& context,const PxVulkanRigidRead& rigid,
                              const PxVulkanContactRead& contacts,const VkCommandBuffer* after,PxU32 count)
{
    return PxReadVulkanSceneInputs(scene,context,rigid,contacts,nullptr,0,nullptr,after,count);
}

bool physx::PxReadVulkanSceneInputs(PxScene& scene,PxVulkanContext& context,const PxVulkanRigidRead& rigid,
                                   const PxVulkanContactRead& contacts,const VkSemaphore* waits,PxU32 waitCount,
                                   const PxVulkanD6Read* joints,const VkCommandBuffer* after,PxU32 count)
{
    PxVulkanSceneReadSubmission sub;
    sub.contacts=&contacts;
    sub.waits=waits;
    sub.waitCount=waitCount;
    sub.joints=joints;
    sub.after=after;
    sub.count=count;
    return PxReadVulkanSceneBatch(scene,context,rigid,sub);
}

bool physx::PxReadVulkanSceneBatch(PxScene& scene,PxVulkanContext& context,const PxVulkanRigidRead& rigid,
                                  const PxVulkanSceneReadSubmission& sub)
{
    const VkSemaphore* waits=sub.waits;
    const PxU32 waitCount=sub.waitCount,count=sub.count;
    const VkCommandBuffer* after=sub.after;
    const PxVulkanContactRead* contacts=sub.contacts;
    const PxVulkanD6Read* joints=sub.joints;
    auto& np=static_cast<NpScene&>(scene);
    NP_WRITE_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.isAPIWriteForbidden() || !np.vulkanAccessReady() ||
       rigid.wait || rigid.signal || rigid.statusOffset==VK_WHOLE_SIZE || count>3 || (count && !after)) return false;
    if(contacts && (contacts->wait || contacts->signal || contacts->data==rigid.indices ||
                    contacts->data==rigid.data)) return false;
    if(waitCount>2 || (waitCount && (!waits || !waits[0])) ||
       (waitCount==2 && (!waits[1] || waits[0]==waits[1]))) return false;
    if(bool(sub.timeline)!=bool(sub.value) || (sub.asynchronous && (!sub.timeline || contacts))) return false;
    if(sub.timeline)
    {
        if(&context!=&vk::dynamicsDevice(*sc.getDynamicsContext()) ||
           !(PxGetVulkanDeviceCapabilities(context).enabledFeatures & PxVulkanDeviceFeature::eTIMELINE_SEMAPHORE)) return false;
        for(PxU32 i=0;i<waitCount;i++) if(waits[i]==sub.timeline) return false;
    }
    vk::SceneReadBatch batch;
    batch.asynchronous=sub.asynchronous;
    batch.contacts=contacts;
    if(contacts) ++batch.count;
    batch.prefix=sub.prefix;
    batch.timeline=sub.timeline;
    batch.value=sub.value;
    batch.waitCount=waitCount;
    batch.waits=waits;
    if(joints)
    {
        if(!contacts || joints->signal || joints->wait || joints->statusOffset==VK_WHOLE_SIZE ||
           joints->data==rigid.data || joints->data==rigid.indices || joints->data==contacts->data ||
           joints->indices==rigid.data || joints->indices==rigid.indices || joints->indices==contacts->data) return false;
        batch.joints=joints;
        ++batch.count; // Reserve slot 2 for the D6 producer.
    }
    for(PxU32 i=0;i<count;i++)
    {
        if(!after[i] || after[i]==sub.prefix) return false;
        for(PxU32 j=0;j<i;j++) if(after[i]==after[j]) return false;
        batch.commands[batch.count++]=after[i];
    }
    return vk::readScene(*sc.getDynamicsContext(),np,context,rigid,batch);
}
