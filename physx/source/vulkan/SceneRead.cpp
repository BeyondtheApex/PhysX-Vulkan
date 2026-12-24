// SPDX-License-Identifier: Apache-2.0
#include "NpScene.h"
#include "NpRigidDynamic.h"
#include "SceneRead.h"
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
    static_assert(sizeof(Params)==48 && sizeof(PxTransform)==28 && sizeof(PxVec3)==12,"Vulkan read layout");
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
    if(!check(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX),"wait for scene read")) return false;
    pending=false;
    return true;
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
        const auto* b=bodies.hasBody(node) ? &bodies.body(node) : nullptr;
        const auto& world=core.getBody2World();
        const auto& local=core.getBody2Actor();
        const auto* direct=bodies.readKinematic(node);
        const auto& lin=direct && (direct->mask&1)?direct->linear:core.getLinearVelocity();
        const auto& ang=direct && (direct->mask&2)?direct->angular:core.getAngularVelocity();
        PxU32 mask=0;
        if(p.offsets[0]!=PX_MAX_U32 && (!b || std::memcmp(&world.q,&b->rotation,16) ||
           std::memcmp(&world.p,&b->position,12) || std::memcmp(&local.q,&b->actorRotation,16) ||
           std::memcmp(&local.p,&b->actorPositionImpulse,12))) mask|=1;
        if(p.offsets[1]!=PX_MAX_U32 && (!b || std::memcmp(&lin,&b->linearMass,12))) mask|=2;
        if(p.offsets[2]!=PX_MAX_U32 && (!b || std::memcmp(&ang,&b->angularClamp,12))) mask|=4;
        if(wantAccel && (!reportsReady || accels[i].mVulkanSolverNode!=node || !bodies.activeReport(node)))
        {
            if(p.offsets[3]!=PX_MAX_U32) mask|=8;
            if(p.offsets[4]!=PX_MAX_U32) mask|=16;
        }
        if(!mask) { words[1+node]=1; continue; }
        PxU32 size=1+14*(mask&1);
        for(PxU32 bits=mask>>1;bits;bits&=bits-1) size+=3;
        if(size>limit-used || !reserve(used+size,used)) return false;
        words=static_cast<PxU32*>(packet.mapped);
        words[1+node]=used;
        PxU32* out=words+used;
        used+=size;
        *out++=mask;
        if(mask&1)
        {
            PxMemCopy(out,&world,28);
            PxMemCopy(out+7,&local,28);
            out+=14;
        }
        if(mask&2) { PxMemCopy(out,&lin,12); out+=3; }
        if(mask&4) { PxMemCopy(out,&ang,12); out+=3; }
        if(mask&8) { PxMemCopy(out,&accels[i].mLinAccel,12); out+=3; }
        if(mask&16) PxMemCopy(out,&accels[i].mAngAccel,12);
    }
    return true;
}

SceneReadSlot* SceneRead::pop()
{
    SceneReadSlot* slot=head;
    head=slot->next;
    slot->next=nullptr;
    if(!head) tail=nullptr;
    return slot;
}

SceneRead::~SceneRead()
{
    // SceneReadPass drains each fence before destroying its packet.
    while(head) { auto* slot=pop(); PX_DELETE(slot); }
}

bool SceneRead::wait()
{
    while(head)
    {
        if(!head->wait()) return false;
        if(head==tail) break;
        auto* slot=pop();
        PX_DELETE(slot);
    }
    return true;
}

bool SceneRead::submit(const NpScene& scene,const SceneBodies& bodies,const PxVulkanRigidRead& r,
                       bool reportsReady,PxU32 nodes)
{
    if(!validRequest(r,ctx.properties.limits.maxStorageBufferRange,scene.getFlagsFast() & PxSceneFlag::eENABLE_BODY_ACCELERATIONS))
        return false;
    // Only poll the front of the queue. A producer may still be waiting
    // for the application to finish submitting the entire batch. Keep the
    // newest completed packet and drop surplus storage after a burst.
    SceneReadSlot* slot=nullptr;
    while(head && !head->busy())
    {
        if(!head->wait()) { PX_DELETE(slot); return false; }
        PX_DELETE(slot);
        slot=pop();
    }
    if(!slot) slot=PX_NEW(SceneReadSlot)(ctx);
    if(!slot) return false;
    if(tail) tail->next=slot;
    else head=slot;
    tail=slot;
    return slot->record(scene,bodies,r,reportsReady,nodes);
}

bool SceneReadSlot::record(const NpScene& scene,const SceneBodies& bodies,const PxVulkanRigidRead& r,
                           bool reportsReady,PxU32 nodes)
{
    if(!pipeline && !init()) return false;
    Params p={};
    p.nodes=nodes;
    p.resident=bodies.nodeCapacity();
    p.count=r.count;
    p.indices=PxU32(r.indexOffset/4);
    for(PxU32 i=0;i<5;++i) p.offsets[i]=r.offsets[i]==VK_WHOLE_SIZE ? PX_MAX_U32 : PxU32(r.offsets[i]/4);
    p.status=r.statusOffset==VK_WHOLE_SIZE ? PX_MAX_U32 : PxU32(r.statusOffset/4);
    if(!snapshot(scene,bodies,p,reportsReady) || !begin()) return false;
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
    return finishRead(r.wait,r.signal);
}

bool SceneReadPass::submitRead(VkSemaphore before,VkSemaphore after)
{
    if(!check(vkEndCommandBuffer(cmd),"end scene read") ||
       !check(vkResetFences(device,1,&fence),"reset scene read fence")) return false;
    const VkPipelineStageFlags waitStage=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo info={};
    info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
    info.commandBufferCount=1;
    info.pCommandBuffers=&cmd;
    info.waitSemaphoreCount=before ? 1u : 0u;
    info.pWaitSemaphores=&before;
    info.pWaitDstStageMask=&waitStage;
    info.signalSemaphoreCount=after ? 1u : 0u;
    info.pSignalSemaphores=&after;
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
       np.getSimulationStage()!=Sc::SimulationStage::eCOMPLETE) return false;
    return vk::readDynamics(*sc.getDynamicsContext(),np,context,request);
}
