// SPDX-License-Identifier: Apache-2.0
#include "VolumeMotion.h"
#include <cmath>

namespace physx { namespace vk {
namespace {
void volumeBarrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
}

bool VolumeMotion::init()
{
    static const PxU32 code[]={
#include "VolumeMotion.inl"
    };
    return pipeline || create(code,sizeof(code),sizeof(p),4);
}

void VolumeMotion::dispatch(Stage stage,PxU32 count)
{
    const PxU32 groups=(count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.phase=stage;
    p.row=width*128;
    volumeBarrier(target);
    bind(target);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,width,rows,1);
}

void VolumeMotion::elasticDispatch(PxU32 stage,PxU32 count,PxU32 start)
{
    const PxU32 groups=(count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    ep.phase=stage;
    ep.row=width*128;
    ep.start=start;
    ep.count=count;
    volumeBarrier(target);
    elastic.bind(target);
    vkCmdPushConstants(target,elastic.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(ep),&ep);
    vkCmdDispatch(target,width,rows,1);
}

bool VolumeMotion::solveElastic(bool velocityIteration)
{
    if(!target || ready || !scheduled) return false;
    if(velocityIteration)
    {
        if(remaining || advanced || ep.first) return false;
    }
    else if((p.flags&1) && !advanced) return false;
    const bool voxel=ep.schedule.arity>1;
    PxU32 start=0;
    for(PxU32 end:ep.schedule.ends)
    {
        if(end>start) elasticDispatch(voxel?6:2,end-start,start);
        start=end;
    }
    if(!voxel) elasticDispatch(3,p.layout.vertices,0);
    else if(p.layout.jacobi)
    {
        elasticDispatch(7,p.layout.tets/ep.schedule.arity-start,start);
        dispatch(Deformation,p.layout.jacobi);
    }
    volumeBarrier(target);
    ep.first=0;
    advanced=false;
    return true;
}

bool VolumeMotion::prepare(VkCommandBuffer commands,const VolumeLayout& l,const VolumeTime& t,
                           const Buffer& input,const Buffer& current,const Buffer& candidate,const Buffer& work,
                           const VolumeSchedule* schedule)
{
    target=VK_NULL_HANDLE;
    const PxU64 limit=ctx.properties.limits.maxStorageBufferRange;
    const PxU64 padded=l.vertices+127ull*(l.bodies-1u);
    if(!commands || !l.bodies || l.vertices/4<l.bodies || l.tets<l.bodies || l.collision<l.bodies ||
       l.jacobi>l.vertices || padded>PX_MAX_U32-128ull*65536 || (t.forcesEachStep && !t.positionIterations) ||
       t.positionIterations>255 || !(t.dt>0) || !std::isfinite(t.dt) || !(t.wakeReset>=0) ||
       !std::isfinite(t.wakeReset) || !(t.velocityScale>=0 && t.velocityScale<=1) ||
       !std::isfinite(t.gx) || !std::isfinite(t.gy) || !std::isfinite(t.gz)) return false;
    const float substep=t.dt/float(t.positionIterations?t.positionIterations:1);
    if(!(substep>0) || !std::isfinite(1.f/substep)) return false;
    const Buffer* data[]={&input,&current,&candidate,&work};
    scheduled=schedule!=nullptr;
    advanced=false;
    if(scheduled)
    {
        const PxU32 arity=schedule->arity;
        if((arity!=1 && arity!=5 && arity!=6) || l.tets%arity) return false;
        const PxU32 elements=l.tets/arity;
        PxU32 start=0;
        for(PxU32 end:schedule->ends)
        {
            if(end<start || end>elements) return false;
            start=end;
        }
        if(arity==1)
        {
            if(start!=l.tets || schedule->copies<l.vertices || schedule->copies>4ull*l.tets) return false;
        }
        else if(schedule->copies || (start<elements)!=(l.jacobi!=0)) return false;
        ep={l,*schedule,0,0,0,0,1,PxU32(t.positionIterations!=0),1.f/substep};
    }
    const PxU64 stateSize=scheduled?schedule->stateBytes(l):l.stateBytes();
    const PxU64 bytes[]={scheduled?schedule->inputBytes(l):l.inputBytes(),stateSize,stateSize,
                         scheduled?schedule->workBytes(l):l.workBytes()};
    for(PxU32 i=0;i<4;++i)
    {
        if(!data[i]->handle || data[i]->size>limit || data[i]->size<bytes[i]) return false;
        for(PxU32 j=0;j<i;++j)
            if(data[i]->handle==data[j]->handle ||
               (data[i]->memory && data[i]->memory==data[j]->memory)) return false;
    }
    if(!init()) return false;
    if(scheduled)
    {
        static const PxU32 code[]={
#include "VolumeElastic.inl"
        };
        if(!elastic.pipeline && !elastic.create(code,sizeof(code),sizeof(ep),4)) return false;
        elastic.updateBindings(data,4);
    }
    updateBindings(data,4);
    target=commands;
    ready=false;
    remaining=t.positionIterations;
    p={l,0,0,PxU32(remaining!=0)|(PxU32(t.forcesEachStep)<<1)|(PxU32(scheduled)<<2),
       t.gx,t.gy,t.gz,t.dt,substep,1.f/t.dt,t.velocityScale,t.wakeReset,1.f/substep};
    volumeBarrier(target);
    vkCmdFillBuffer(target,work.handle,0,bytes[3],0);
    dispatch(Headers,l.bodies);
    dispatch(Topology,PxMax(l.tets,l.jacobi));
    if(scheduled && schedule->arity>1)
    {
        elasticDispatch(4,l.tets/schedule->arity,0);
        elasticDispatch(5,l.vertices,0);
    }
    else if(scheduled)
    {
        elasticDispatch(0,PxMax(l.vertices,l.tets),0);
        elasticDispatch(1,PxMax(l.vertices,l.tets),0);
    }
    dispatch(Predict,PxU32(padded));
    return embed();
}

bool VolumeMotion::resume(VkCommandBuffer commands,const VolumeTime& time)
{
    if(!commands || !target || ready || advanced || time.dt!=p.dt || time.positionIterations>255 ||
       (time.positionIterations!=0)!=((p.flags&1)!=0)) return false;
    target=commands;
    remaining=time.positionIterations;
    p.step=p.dt/float(remaining?remaining:1);
    p.velocityScale=time.velocityScale;
    // Both the elastic and external CUDA passes receive the host reciprocal.
    // A device reciprocal can round differently (e.g. 1/64 s split seven ways).
    ep.invStep=p.invStep=1.f/p.step;
    return p.step>0 && std::isfinite(ep.invStep);
}

bool VolumeMotion::step()
{
    if(!target || !remaining || ready) return false;
    if(scheduled && advanced) return false;
    advanced=true;
    --remaining;
    dispatch(Step,p.layout.vertices);
    volumeBarrier(target);
    return true;
}
bool VolumeMotion::applyExternal()
{
    if(!target || ready) return false;
    dispatch(External,p.layout.vertices);
    volumeBarrier(target);
    return true;
}
bool VolumeMotion::applyDeformation()
{
    if(!target || ready) return false;
    if(p.layout.jacobi)
    {
        dispatch(Deformation,p.layout.jacobi);
        volumeBarrier(target);
    }
    return true;
}
bool VolumeMotion::embed()
{
    if(!target || ready) return false;
    dispatch(Embed,p.layout.collision);
    volumeBarrier(target);
    return true;
}
bool VolumeMotion::finalize()
{
    if(!target || ready || remaining || (scheduled && (ep.first || advanced)) || !embed()) return false;
    dispatch(Finalize,p.layout.vertices+127*(p.layout.bodies-1));
    dispatch(Sleep,p.layout.bodies);
    volumeBarrier(target);
    ready=true;
    return true;
}
bool VolumeMotion::report(const Buffer& work,const Buffer& candidate,const Buffer& readback)
{
    if(!target || !ready || !scheduled || p.layout.bodies!=1 || !work.handle ||
       work.size<ep.schedule.workBytes(p.layout)+32 || !candidate.handle || candidate.size<p.layout.stateBytes() ||
       !readback.handle || readback.size<64 || work.handle==readback.handle || candidate.handle==readback.handle) return false;
    const VkBufferCopy info[]={{0,0,16},{work.size-32,16,32}};
    const VkBufferCopy wake={p.layout.stateBytes()-16,48,16};
    vkCmdCopyBuffer(target,work.handle,readback.handle,2,info);
    vkCmdCopyBuffer(target,candidate.handle,readback.handle,1,&wake);
    volumeBarrier(target);
    return true;
}

bool VolumeMotion::commit()
{
    if(!target || !ready) return false;
    dispatch(Commit,PxU32(p.layout.stateBytes()/16)+(scheduled?p.layout.tets:0));
    volumeBarrier(target);
    target=VK_NULL_HANDLE;
    return true;
}
} }
