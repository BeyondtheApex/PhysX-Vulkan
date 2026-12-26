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

void VolumeMotion::dispatch(Stage stage,PxU32 count,bool beginPipeline)
{
    const PxU32 groups=(count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.phase=stage;
    p.row=width*128;
    if(beginPipeline)
    {
        volumeBarrier(target);
        bind(target);
    }
    else
        vkCmdBindDescriptorSets(target,VK_PIPELINE_BIND_POINT_COMPUTE,pipelineLayout,0,1,&set,0,nullptr);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,width,rows,1);
}

void VolumeMotion::elasticDispatch(PxU32 stage,PxU32 count,PxU32 start,bool beginPipeline)
{
    const PxU32 groups=(count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    ep.phase=stage;
    ep.row=width*128;
    ep.start=start;
    ep.count=count;
    if(beginPipeline)
    {
        volumeBarrier(target);
        elastic.bind(target);
    }
    else
        vkCmdBindDescriptorSets(target,VK_PIPELINE_BIND_POINT_COMPUTE,elastic.pipelineLayout,0,1,&elastic.set,0,nullptr);
    vkCmdPushConstants(target,elastic.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(ep),&ep);
    vkCmdDispatch(target,width,rows,1);
}

bool VolumeMotion::solveElastic(bool velocityIteration)
{
    VolumeMotion* pass=this;
    return solveElasticBatch(&pass,1,velocityIteration);
}

bool VolumeMotion::solveElasticBatch(VolumeMotion* const* passes,PxU32 count,bool velocityIteration)
{
    if(!count || !passes || !passes[0]) return false;
    const auto& head=*passes[0];
    for(PxU32 j=0;j<count;++j)
    {
        if(!passes[j]) return false;
        const auto& m=*passes[j];
        if(!m.target || m.ready || !m.scheduled || m.target!=head.target) return false;
        if(velocityIteration)
        {
            if(m.remaining || m.advanced || m.ep.first) return false;
        }
        else if((m.p.flags&1) && !m.advanced) return false;
    }

    // Each partition forwards corners to later partitions of the SAME
    // volume. Order partitions with a full dependency, but let the device
    // overlap all the disjoint grids between two such dependencies.
    const PxU32 partitions=sizeof(head.ep.schedule.ends)/sizeof(head.ep.schedule.ends[0]);
    for(PxU32 k=0;k<=partitions;++k)
    {
        VkPipeline bound=VK_NULL_HANDLE;
        for(PxU32 j=0;j<count;++j)
        {
            auto& m=*passes[j];
            const auto& s=m.ep.schedule;
            const bool first=m.elastic.pipeline!=bound;
            const bool voxel=s.arity>1;
            const PxU32 start=k?s.ends[k-1]:0;
            if(k<partitions)
            {
                if(s.ends[k]==start) continue;
                m.elasticDispatch(voxel?6:2,s.ends[k]-start,start,first);
            }
            else if(!voxel) m.elasticDispatch(3,m.p.layout.vertices,0,first);
            else if(m.p.layout.jacobi) m.elasticDispatch(7,m.p.layout.tets/s.arity-start,start,first);
            else continue;
            bound=m.elastic.pipeline;
        }
    }
    for(PxU32 j=0;j<count;++j)
    {
        auto& m=*passes[j];
        if(m.ep.schedule.arity>1 && m.p.layout.jacobi) m.dispatch(Deformation,m.p.layout.jacobi);
        m.ep.first=0;
        m.advanced=false;
    }
    volumeBarrier(head.target);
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

// Like elastic partitions, a motion wave only touches each frame's own
// buffers. No caller may mix two stages in a wave. A fresh pipeline bind
// includes a full barrier, including before the first grid of every wave.
bool VolumeMotion::motionWave(VolumeMotion* const* passes,PxU32 count,Stage stage)
{
    if(!count || !passes || !passes[0]) return false;
    VkPipeline bound=VK_NULL_HANDLE;
    for(PxU32 j=0;j<count;++j)
    {
        if(!passes[j]) return false;
        auto& m=*passes[j];
        if(!m.target || m.target!=passes[0]->target || m.ready) return false;
        const auto& l=m.p.layout;
        PxU32 n=l.vertices;
        switch(stage)
        {
            case Step:
                if(!m.remaining || (m.scheduled && m.advanced)) return false;
                m.advanced=true;
                --m.remaining;
                break;
            case External: break;
            case Embed:
                // Only finalizeBatch embeds through this helper.
                if(m.remaining || (m.scheduled && (m.ep.first || m.advanced))) return false;
                n=l.collision;
                break;
            case Finalize: n+=127*(l.bodies-1); break;
            case Sleep: n=l.bodies; break;
            default: return false;
        }
        m.dispatch(stage,n,m.pipeline!=bound);
        bound=m.pipeline;
        if(stage==Sleep) m.ready=true;
    }
    return true;
}

bool VolumeMotion::stepBatch(VolumeMotion* const* passes,PxU32 count)
{
    if(!motionWave(passes,count,Step)) return false;
    volumeBarrier(passes[0]->target);
    return true;
}

bool VolumeMotion::applyExternalBatch(VolumeMotion* const* passes,PxU32 count)
{
    if(!motionWave(passes,count,External)) return false;
    volumeBarrier(passes[0]->target);
    return true;
}

bool VolumeMotion::step()
{
    VolumeMotion* pass=this;
    return stepBatch(&pass,1);
}
bool VolumeMotion::applyExternal()
{
    VolumeMotion* pass=this;
    return applyExternalBatch(&pass,1);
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
bool VolumeMotion::finalizeBatch(VolumeMotion* const* passes,PxU32 count)
{
    if(!motionWave(passes,count,Embed) || !motionWave(passes,count,Finalize) ||
       !motionWave(passes,count,Sleep)) return false;
    volumeBarrier(passes[0]->target);
    return true;
}
bool VolumeMotion::finalize()
{
    VolumeMotion* pass=this;
    return finalizeBatch(&pass,1);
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
