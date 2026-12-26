// SPDX-License-Identifier: Apache-2.0
#include "ParticleSimulation.h"
#include "ParticleDiffuse.h"
#include "NpPBDParticleSystem.h"

namespace physx { namespace vk {

void particleEventBarrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}

namespace {
// The scene guard identifies the recording scene without a global registry.
// Restore it on every exit, including a callback that rejects the recording.
thread_local const bool* callbackScene=nullptr;
struct CallbackScene
{
    const bool* previous=callbackScene;
    NpScene* restore=nullptr;
    explicit CallbackScene(PxPBDParticleSystem* system)
    {
        auto* actor=static_cast<NpPBDParticleSystem*>(system);
        callbackScene=actor?actor->vulkan().bindings.sceneGuard:nullptr;
        // Split prediction records onBegin synchronously before simulate()
        // forbids writes. Workers already run under the scene write guard.
        NpScene* scene=actor?actor->getNpScene():nullptr;
        if(scene && !scene->isAPIWriteForbidden())
        {
            scene->setAPIWriteToForbidden();
            restore=scene;
        }
    }
    ~CallbackScene()
    {
        if(restore) restore->setAPIWriteToAllowed();
        callbackScene=previous;
    }
};
}

PxU32 ParticleLink::offset() const
{
    if(callbackScene && owner && owner->sceneGuard==callbackScene) return callbackStart;
    return start.load(std::memory_order_relaxed);
}

bool recordParticleEvent(VkCommandBuffer cmd,PxVulkanParticleSystemCallback& callback,
                         ParticleEvent event,const PxVulkanParticleSystemViews& views)
{
    CallbackScene scope(views.system);
    particleEventBarrier(cmd);
    if(!(callback.*event)(views,cmd)) return false;
    particleEventBarrier(cmd);
    return true;
}

ParticleSimulation::ParticleSimulation(Context& ctx)
    :predict(ctx),density(ctx),bounds(ctx),primitives(ctx),diffusePrimitives(ctx),constraints(ctx),transfers{ParticleTransfer(ctx),ParticleTransfer(ctx)} {}

ParticleSimulation::~ParticleSimulation()
{
    PX_ASSERT(!pending && !recording);
    Buffer* buffers[]={&state[0],&state[1],&metadata[0],&metadata[1],&volumes[0],&volumes[1],&work,&ordered,&contacts,&fluid,&readback,
                       &retiredOrdered,&retiredContacts,&rigid.staged,&rigid.sums};
    for(auto* b:buffers)
        b->destroy(predict.device);
}

bool ParticleSimulation::ensure(Buffer& buffer,PxU64 words,bool host,Buffer* retired)
{
    if(!words || words>predict.ctx.properties.limits.maxStorageBufferRange/4) return false;
    if(buffer.size>=4*words) return true;
    Buffer replacement;
    if(!replacement.create(predict.ctx,4*words,host)) return false;
    // onBegin commands may still reference the previous scratch allocation.
    // A canceled recording may leave the last successful allocation
    // retired. Keep it until a replacement frame has been accepted.
    if(retired && !retired->handle) *retired=buffer;
    else buffer.destroy(predict.device);
    buffer=replacement;
    return true;
}

namespace {
void upload(VkCommandBuffer cmd,VkBuffer dst,PxU64 offset,const void* src,PxU64 bytes)
{
    const PxU8* data=static_cast<const PxU8*>(src);
    while(bytes)
    {
        const PxU64 size=PxMin<PxU64>(bytes,65536);
        vkCmdUpdateBuffer(cmd,dst,offset,size,data);
        offset+=size;
        data+=size;
        bytes-=size;
    }
}
}

bool ParticleSimulation::record(VkCommandBuffer cmd,const ParticleStep& step,const ParticleSlice* slices,PxU32 num)
{
    if(!prepare(cmd,step,slices,num,nullptr)) return false;
    if(solve(cmd) && publish(cmd)) return true;
    PxU32 ignored;
    complete(false,ignored);
    return false;
}

bool ParticleSimulation::prepare(VkCommandBuffer cmd,const ParticleStep& step,const ParticleSlice* slices,PxU32 num,
    const ParticleBounds::Leaf* leaf,const ParticleBounds::Input* diffuse)
{
    const ParticleGrid& g=step.grid;
    const PxU64 n=g.capacity,groups=g.groups,materials=PxU64(g.materials)*g.materialStride;
    const PxU64 slots=n*step.maxNeighbors,maxWords=predict.ctx.properties.limits.maxStorageBufferRange/4;
    if(pending || recording || !cmd || !n || !step.groups || !groups || !step.materials || !materials || g.materialStride<15 ||
       !g.x || !g.y || !g.z || PxU64(g.x)*g.y>PX_MAX_U32/g.z || !slots || slots>maxWords/3 ||
       materials>maxWords || (num && !slices) || (g.flags&ParticleGrid::eDIFFUSE) ||
       (step.boundary && (!step.boundary->handle || step.boundary->size<4*n))) return false;

    bool rest=false;
    for(PxU32 i=0;i<num;++i) if(slices[i].rest.handle) rest=true;
    // A rest-filtered pair may reference either particle. Never leave
    // part of the rest bank uninitialized when working with mixed buffers.
    if(rest)
        for(PxU32 i=0;i<num;++i)
            if(slices[i].count && !slices[i].rest.handle) return false;

    const PxU64 cells=PxU64(g.x)*g.y*g.z;
    const PxU64 scratch=PxMax(4+8*groups+15*n,4+4*groups+16*n+2*slots);
    Buffer& flat=state[next];
    Buffer& meta=metadata[next];
    if(!ensure(flat,16*n) || !ensure(meta,1+n+groups+materials+(rest?4*n:0)) ||
       !ensure(work,4+27*n) || !ensure(ordered,20*n+2*cells,false,step.views?&retiredOrdered:nullptr) ||
       !ensure(contacts,3*slots+n,false,step.views?&retiredContacts:nullptr) ||
       !ensure(volumes[next],ParticleBounds::words(g.capacity,diffuse?diffuse->capacity:0)) ||
       !ensure(fluid,scratch) || !ensure(readback,step.views?3u:1u,true)) return false;

    ParticleTransfer& transfer=transfers[next];
    if(!transfer.gather(cmd,g,flat,meta,leaf?leaf->status:fluid,slices,num,committed(),beginInput?&work:nullptr))
        return false;
    if(beginInput) particleEventBarrier(cmd); // gather finishes reading work before prediction reuses it
    upload(cmd,meta.handle,4*(1+n),step.groups,4*groups);
    upload(cmd,meta.handle,4*(1+n+groups),step.materials,4*materials);
    vkCmdFillBuffer(cmd,work.handle,0,16,0);
    vkCmdFillBuffer(cmd,fluid.handle,0,16,0);
    const PxU64 boundary=4*(4+4*groups+7*n);
    if(step.boundary)
    {
        const VkBufferCopy copy={0,boundary,4*n};
        vkCmdCopyBuffer(cmd,step.boundary->handle,fluid.handle,1,&copy);
    }
    else vkCmdFillBuffer(cmd,fluid.handle,boundary,4*n,0);
    // The callback exposes only neighbor indices/counts and read-only
    // phases. Both immediate and deferred ordering use the same policy.
    const ParticlePredict::Neighborhood neighbors={contacts,step.maxNeighbors,step.solidRestOffset,rest,true};
    const ParticleBounds::Input main={flat,meta,work,g.capacity};
    if(!predict.project(cmd,g,flat,meta,work,&ordered,&neighbors,deferOrder) ||
       !bounds.record(cmd,main,diffuse,(g.flags&ParticleGrid::eTGS)!=0,step.speculative,
                      step.contactDistance,volumes[next],leaf)) return false;
    sceneStatus=leaf?leaf->status:Buffer();
    if(step.views)
    {
        auto& v=*step.views;
        const PxU64 live=transfer.count();
        if(live!=v.nbParticles) return false;
        auto range=[](const Buffer& b,PxU64 offset,PxU64 count) {
            return PxVulkanParticleRange{b.handle,4*offset,4*count};
        };
        v.positionInvMass=range(flat,0,4*live);
        v.velocity=range(flat,4*n,4*live);
        v.phase=range(meta,1,live);
        v.sortedPositionInvMass=range(ordered,0,4*live);
        v.sortedVelocity=range(ordered,4*n,4*live);
        v.sortedPhase=range(ordered,16*n,live);
        v.unsortedToSorted=range(ordered,17*n,live);
        v.sortedToUnsorted=range(ordered,19*n,live);
        v.neighborCount=range(contacts,3*slots,live);
        v.neighborIndices=range(contacts,2*slots,live*step.maxNeighbors);
        v.groupMaterials=range(meta,1+n,groups);
        v.materials=range(meta,1+n+groups,materials);
        v.hasState=true;
    }
    prepared=step;
    hasRest=rest;
    recording=cmd;
    return true;
}

bool ParticleSimulation::solve(VkCommandBuffer cmd)
{
    return constrain(cmd) && advance(cmd) && integrate(cmd);
}

bool ParticleSimulation::stageBodies(VkCommandBuffer cmd)
{
    const auto& batch=*prepared.constraints;
    const PxU64 words=batch.bodyWords(batch.nodes,batch.slots,0);
    if(!batch.bodies.handle || batch.links || !batch.slots || batch.bodies.size<4*words ||
       !ensure(rigid.staged,words) || !ensure(rigid.sums,rigid.sumWords(batch.slots))) return false;
    particleEventBarrier(cmd);
    const VkBufferCopy copy={0,0,4*words};
    vkCmdCopyBuffer(cmd,batch.bodies.handle,rigid.staged.handle,1,&copy);
    return true;
}

void ParticleSimulation::resetBodySums(VkCommandBuffer cmd)
{
    particleEventBarrier(cmd);
    vkCmdFillBuffer(cmd,rigid.sums.handle,0,4*rigid.sumWords(prepared.constraints->slots),0);
}

bool ParticleSimulation::constrain(VkCommandBuffer cmd)
{
    if(!cmd || cmd!=recording || constrained) return false;
    const bool bodies=prepared.constraints!=nullptr;
    if(bodies && !stageBodies(cmd)) return false;
    if(!beginConstraints(cmd,bodies?&rigid:nullptr,bodies)) return false;
    for(PxU32 i=0;i<prepared.iterations.updates;++i)
    {
        if(bodies) resetBodySums(cmd);
        if(!iterateConstraints(cmd,i)) return false;
    }
    return endConstraints(cmd);
}

bool ParticleSimulation::beginConstraints(VkCommandBuffer cmd,const ParticleBodyIteration* shared,bool last)
{
    if(!cmd || cmd!=recording || constrained) return false;
    const ParticlePredict::Neighborhood neighbors={contacts,prepared.maxNeighbors,prepared.solidRestOffset,hasRest,true};
    if(deferOrder)
        predict.recordOrder(cmd,prepared.grid,state[next],metadata[next],work,ordered,&neighbors);
    if(sceneStatus.handle)
    {
        // Every participating system contributed its prediction status to
        // the shared word before BP. Forward any failure to all solvers.
        VkMemoryBarrier dependency={};
        dependency.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        dependency.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
        dependency.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0,1,&dependency,0,nullptr,0,nullptr);
        const VkBufferCopy copy={0,0,4};
        vkCmdCopyBuffer(cmd,sceneStatus.handle,work.handle,1,&copy);
    }
    const auto& g=prepared.grid;
    const bool tgs=(g.flags&ParticleGrid::eTGS)!=0;
    if(prepared.primitives)
    {
        const auto& f=prepared.fluid;
        const ParticlePrimitiveBoundary boundary={fluid,4+4*g.groups+7*g.capacity,f.restOffset,
            1.f/f.radius,f.spiky1,f.boundary};
        if(!primitives.record(cmd,*prepared.primitives,ordered,work,g.capacity,transfers[next].count(),
           prepared.contactDistance,prepared.shapeRestOffset,prepared.speculative,tgs,false,
           f.boundary>0.f?&boundary:nullptr)) return false;
    }
    if(prepared.diffusePrimitives)
    {
        if(!prepared.diffuse) return false;
        const auto input=prepared.diffuse->input();
        if(!diffusePrimitives.recordBatch(cmd,*prepared.diffusePrimitives,input.state,work,input.capacity,
            prepared.diffuse->active(),prepared.contactDistance,prepared.shapeRestOffset,prepared.speculative,tgs,true,
            nullptr,prepared.primitives))
            return false;
    }
    if(prepared.constraints && (!prepared.primitives || (prepared.constraints->links && (!shared || shared->staged.handle)) ||
       !constraints.prepare(cmd,*prepared.primitives,*prepared.constraints,g,transfers[next].count(),
           prepared.iterations,prepared.shapeRestOffset,ordered,metadata[next],state[next],work,fluid,
           shared,sceneStatus.handle?&sceneStatus:&fluid,last))) return false;
    publishRigid=last;
    return density.beginIterations(cmd,g,prepared.fluid,prepared.iterations,ordered,metadata[next],
                                   work,neighbors,fluid,state[next],&prepared.motion);
}

bool ParticleSimulation::iterateConstraints(VkCommandBuffer cmd,PxU32 iteration,bool defer)
{
    return density.iterate(cmd,prepared.grid,prepared.fluid,prepared.iterations,&prepared.motion,iteration,
                           prepared.constraints?&constraints:nullptr,defer,
                           prepared.iterations.transient && !defer && prepared.views && sceneStatus.handle &&
                           !prepared.callback && !prepared.reportConstraints && !prepared.diffuse);
}

bool ParticleSimulation::endConstraints(VkCommandBuffer cmd)
{
    if(!density.endIterations(prepared.grid,&prepared.motion)) return false;
    if(sceneStatus.handle && prepared.reportConstraints) bounds.merge(cmd,state[next],fluid,sceneStatus,volumes[next]);
    constrained=true;
    return true;
}

bool ParticleSimulation::advance(VkCommandBuffer cmd)
{
    if(!cmd || cmd!=recording || !constrained || advanced) return false;
    if(prepared.callback && transfers[next].count() &&
       (!prepared.views || !recordParticleEvent(cmd,*prepared.callback,&PxVulkanParticleSystemCallback::onAdvance,
                                                *prepared.views))) return false;
    advanced=true;
    return true;
}

bool ParticleSimulation::integrate(VkCommandBuffer cmd)
{
    if(!cmd || cmd!=recording || !advanced || solved) return false;
    const ParticlePredict::Neighborhood neighbors={contacts,prepared.maxNeighbors,prepared.solidRestOffset,hasRest,true};
    if(prepared.diffuse) prepared.diffuse->solve(cmd,prepared,ordered,fluid);
    if(!density.finishMotion(cmd,prepared.grid,prepared.fluid,ordered,metadata[next],neighbors,fluid)) return false;
    if(sceneStatus.handle)
    {
        if(prepared.reportConstraints) bounds.repeatMerge(cmd);
        else bounds.merge(cmd,state[next],fluid,sceneStatus,volumes[next]);
    }
    solved=true;
    return true;
}

bool ParticleSimulation::publish(VkCommandBuffer cmd)
{
    if(!cmd || cmd!=recording || !solved) return false;
    constrained=advanced=solved=false;
    recording=VK_NULL_HANDLE;
    if(publishRigid) constraints.publishBodies(cmd);
    if(prepared.diffuse) prepared.diffuse->publish(cmd,sceneStatus.handle?sceneStatus:fluid);
    transfers[next].publish();
    // User writes are gated on-device. Keep the diffuse warning separate from sticky failure.
    const VkBufferCopy result={0,0,4};
    vkCmdCopyBuffer(cmd,sceneStatus.handle?sceneStatus.handle:fluid.handle,readback.handle,1,&result);
#if PX_ENABLE_SIM_STATS
    if(prepared.views && prepared.primitives)
    {
        // Primary rigid contact CSR total. Diffuse projection has its own
        // independent budget and must not inflate maxParticleContacts.
        const VkBufferCopy total={4,8,4};
        vkCmdCopyBuffer(cmd,prepared.primitives->contacts.handle,readback.handle,1,&total);
    }
#endif
    if(prepared.views && prepared.diffusePrimitives)
    {
        const VkBufferCopy warning={12,4,4};
        vkCmdCopyBuffer(cmd,prepared.diffusePrimitives->contacts.handle,readback.handle,1,&warning);
    }
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
    pending=true;
    return true;
}

bool ParticleSimulation::complete(bool submitted,PxU32& status)
{
    status=PX_MAX_U32;
    if(!pending)
    {
        recording=VK_NULL_HANDLE;
        constrained=advanced=solved=false;
        return false;
    }
    pending=false;
    if(!submitted) return false;
    status=*static_cast<const PxU32*>(readback.mapped);
    if(status) return false;
    if(prepared.views && prepared.diffusePrimitives)
    {
        const PxU32 excess=static_cast<const PxU32*>(readback.mapped)[1];
        if(excess) PxGetFoundation().error(PxErrorCode::eDEBUG_WARNING,PX_FL,
            "Vulkan diffuse particle projection ignored %u excess contacts at the limit of 12 per particle.",excess);
    }
    retiredOrdered.destroy(predict.device);
    retiredContacts.destroy(predict.device);
    valid=true;
    next^=1;
    return true;
}
} }
