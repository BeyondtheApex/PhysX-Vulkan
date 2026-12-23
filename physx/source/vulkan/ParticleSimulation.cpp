// SPDX-License-Identifier: Apache-2.0
#include "ParticleSimulation.h"

namespace physx { namespace vk {

ParticleSimulation::ParticleSimulation(Context& ctx)
    :predict(ctx),density(ctx),transfers{ParticleTransfer(ctx),ParticleTransfer(ctx)} {}

ParticleSimulation::~ParticleSimulation()
{
    PX_ASSERT(!pending);
    Buffer* buffers[]={&state[0],&state[1],&metadata[0],&metadata[1],&work,&ordered,&contacts,&fluid,&readback};
    for(auto* b:buffers)
        b->destroy(predict.device);
}

bool ParticleSimulation::ensure(Buffer& buffer,PxU64 words,bool host)
{
    if(!words || words>predict.ctx.properties.limits.maxStorageBufferRange/4) return false;
    if(buffer.size>=4*words) return true;
    Buffer replacement;
    if(!replacement.create(predict.ctx,4*words,host)) return false;
    buffer.destroy(predict.device);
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
    const ParticleGrid& g=step.grid;
    const PxU64 n=g.capacity,groups=g.groups,materials=PxU64(g.materials)*g.materialStride;
    const PxU64 slots=n*step.maxNeighbors,maxWords=predict.ctx.properties.limits.maxStorageBufferRange/4;
    if(pending || !cmd || !n || !step.groups || !groups || !step.materials || !materials || g.materialStride<15 ||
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
       !ensure(work,4+27*n) || !ensure(ordered,20*n+2*cells) || !ensure(contacts,3*slots+n) ||
       !ensure(fluid,scratch) || !ensure(readback,1,true)) return false;

    ParticleTransfer& transfer=transfers[next];
    if(!transfer.gather(cmd,g,flat,meta,fluid,slices,num,committed())) return false;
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
    const ParticlePredict::Neighborhood neighbors={contacts,step.maxNeighbors,step.solidRestOffset,rest};
    if(!predict.record(cmd,g,flat,meta,work,&ordered,&neighbors) ||
       !density.solve(cmd,g,step.fluid,step.iterations,ordered,meta,work,neighbors,fluid,flat,&step.motion)) return false;
    transfer.publish();
    // Copy just the sticky status. User writes are gated on-device.
    const VkBufferCopy result={0,0,4};
    vkCmdCopyBuffer(cmd,fluid.handle,readback.handle,1,&result);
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
    if(!pending) return false;
    pending=false;
    if(!submitted) return false;
    status=*static_cast<const PxU32*>(readback.mapped);
    if(status) return false;
    valid=true;
    next^=1;
    return true;
}
} }
