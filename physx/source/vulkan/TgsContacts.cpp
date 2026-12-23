// SPDX-License-Identifier: Apache-2.0
#include "TgsContacts.h"

namespace physx { namespace vk {
bool TgsContacts::init()
{
    static_assert(sizeof(Params)==72, "TGS contact constants");
    static const PxU32 code[] = {
#include "TgsContacts.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4);
}

bool TgsContacts::prepare(const AverageParams& p, const ContactStream& stream, const Buffer& velocities,
                          const Buffer& active, const Buffer& status)
{
    const PxU32 count = p.averageBase/192;
    const PxU64 bytes = stream.patches(p)*sizeof(TgsContactPatch)+PxU64(stream.rows)*sizeof(TgsContactRow);
    const PxU64 output = p.averageBase+96*((PxU64(p.bodies)*p.slabs+31)/32);
    if(!p.bodies || p.averageBase%192 || p.outputBase!=output || bytes>stream.data.size ||
       (stream.staticCount && !stream.staticWidth) ||
       (count ? (!stream.partitions || !stream.ends || stream.ends[stream.partitions-1]!=count)
              : (!stream.staticCount || stream.partitions || p.slabs!=1)))
        return false;
    for(PxU32 i=1;i<stream.partitions;++i)
        if(stream.ends[i]<stream.ends[i-1]) return false;
    const PxU32 total = p.start+p.bodies;
    params = {p.start,total,total+p.articulations,p.slabs,count,stream.rows,0,0,0,0,0,0,
              stream.staticCount,stream.staticWidth,PxU32(stream.staticBase(p)),PxU32(stream.patches(p)),stream.staticJobs(p),
              stream.joints ? PxU32(stream.jointBase(p)) : 0u};
    partitions = stream.partitions;
    ends = stream.ends;
    joints=stream.joints;
    const Buffer* bindings[] = {&velocities,&active,&stream.data,&status};
    if(joints)
    {
        if(!mixed.pipeline)
        {
            static const PxU32 code[] = {
#include "TgsJointSolve.inl"
            };
            if(!mixed.create(code,sizeof(code),sizeof(Params),4)) return false;
        }
        mixed.updateBindings(bindings,4);
    }
    else updateBindings(bindings,4);
    return true;
}

void TgsContacts::dispatch(VkCommandBuffer target, Stage stage, PxU32 first, PxU32 end)
{
    if(first==end) return;
    const PxU32 groups = stage>=ClaimStatic ? (end-first+127)/128 : (end-first+3)/4;
    const PxU32 rows = (groups+65534)/65535;
    const PxU32 width = (groups+rows-1)/rows;
    params.stage = stage;
    params.first = first;
    params.end = end;
    params.rowSize = width*128;
    ComputePass& pass=joints ? mixed : static_cast<ComputePass&>(*this);
    pass.bind(target);
    vkCmdPushConstants(target,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(target,width,rows,1);
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,1,&barrier,0,NULL,0,NULL);
}

void TgsContacts::validate(VkCommandBuffer target)
{
    for(PxU32 i=0;i<partitions;++i)
        dispatch(target,Claim,i ? ends[i-1] : 0,ends[i]);
    dispatch(target,Check,0,params.batchCount);
    dispatch(target,ClaimStatic,0,params.staticCount);
}

void TgsContacts::mark(VkCommandBuffer target, float elapsed, float minPen)
{
    params.elapsed = elapsed;
    params.minPen = minPen;
    dispatch(target,Mark,0,params.batchCount);
}

void TgsContacts::solve(VkCommandBuffer target)
{
    for(PxU32 i=0;i<partitions;++i)
        dispatch(target,Solve,i ? ends[i-1] : 0,ends[i]);
}

void TgsContacts::solveStatic(VkCommandBuffer target)
{
    if(!params.staticCount) return;
    dispatch(target,SolveStatic,0,params.jobs ? params.jobs : params.staticCount);
    dispatch(target,MergeStatic,0,params.total-params.start);
}
} }
