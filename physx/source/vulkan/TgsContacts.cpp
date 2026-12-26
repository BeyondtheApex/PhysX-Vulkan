// SPDX-License-Identifier: Apache-2.0
#include "TgsContacts.h"
#include "TgsJointData.h"
#include "TgsPrepData.h"
#include "PxConstraintDesc.h"
#include "PxConstraint.h"

namespace physx { namespace vk {
bool TgsContacts::init()
{
    static_assert(sizeof(Params)==104, "TGS contact constants");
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
              : (!stream.staticCount || stream.partitions || (p.slabs!=1 && !p.articulations))))
        return false;
    for(PxU32 i=1;i<stream.partitions;++i)
        if(stream.ends[i]<stream.ends[i-1]) return false;
    const PxU32 total = p.start+p.bodies;
    params = {p.start,total,total+p.articulations,p.slabs,count,stream.rows,0,0,0,0,0,0,
              stream.staticCount,stream.staticWidth,PxU32(stream.staticBase(p)),PxU32(stream.patches(p)),stream.staticJobs(p),
              stream.joints ? PxU32(stream.jointBase(p)) : 0u,0,0,stream.reportJoints,PxU32(stream.wholeIsland),0,0,0,1};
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

bool TgsContacts::prepareJoints(const ContactStream& stream,const Buffer& status,float step,float invDt)
{
    static_assert(sizeof(Px1DConstraint)==80 && offsetof(Px1DConstraint,mods)==64 &&
                  offsetof(Px1DConstraint,flags)==72 && offsetof(Px1DConstraint,solveHint)==74 &&
                  Px1DConstraintFlag::eANGULAR_CONSTRAINT==64 && PxConstraintSolveHint::eEQUALITY==2048 &&
                  PxConstraintFlag::eDISABLE_PREPROCESSING==256 && sizeof(PrepParams)==56,"1D shader ABI");
    const JointStream& j=*stream.jointInput;
    if(!j.joints || !params.patches || !PxIsFinite(j.dt) || j.dt<=0 || !PxIsFinite(j.invStep) || j.invStep<=0 ||
       !PxIsFinite(j.lengthScale) || j.lengthScale<=0 || !PxIsFinite(j.bias) || j.bias<0 ||
       PxU64(j.joints)*sizeof(TgsJointInput)+PxU64(j.rows)*sizeof(Px1DConstraint)>j.source.size) return false;
    if(j.d6 && !d6Prep.prepare(j,status,params.total)) return false;
    if(!jointPrep.pipeline)
    {
        static const PxU32 code[] = {
#include "TgsJointPrep.inl"
        };
        if(!jointPrep.create(code,sizeof(code),sizeof(PrepParams),4)) return false;
    }
    const Buffer* bindings[]={&j.source,&j.frames,&stream.data,&status};
    jointPrep.updateBindings(bindings,4);
    prepParams={params.patches,j.joints,j.rows,0,step,j.invStep,j.dt,invDt,j.lengthScale,j.bias,0,params.total,params.start,0};
    return true;
}

bool TgsD6::prepare(const JointStream& j,const Buffer& status,PxU32 bodies)
{
    if(!j.d6 || !bodies || j.d6>j.joints || PxU64(j.d6)*TgsJointHeader::MaxRows>j.rows ||
       PxU64(j.joints)*sizeof(TgsJointInput)+PxU64(j.rows)*sizeof(Px1DConstraint)+
       PxU64(j.d6)*sizeof(TgsD6Input)>j.source.size || status.size<4 ||
       PxU64(bodies)*sizeof(TgsPrepBody)+PxU64(j.joints)*sizeof(TgsManifold)>j.frames.size) return false;
    if(!pipeline)
    {
        static const PxU32 code[] = {
#include "TgsD6.inl"
        };
        if(!create(code,sizeof(code),sizeof(Params),3)) return false;
    }
    const Buffer* inputs[]={&j.source,&j.frames,&status};
    updateBindings(inputs,3);
    params={j.d6,j.joints,j.rows,bodies,0,0};
    return true;
}

void TgsD6::record(VkCommandBuffer target,PxU32 firstJoint)
{
    const PxU32 groups=(params.count+63)/64,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    params.firstJoint=firstJoint;
    params.width=width*64;
    bind(target);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(target,width,rows,1);
}

void TgsContacts::generateJoints(VkCommandBuffer target)
{
    const PxU32 groups=(prepParams.patches+31)/32,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    prepParams.width=32*width;
    jointPrep.bind(target);
    // Validate every immutable input before any lane changes its arena.
    for(PxU32 stage=0;stage<2;++stage)
    {
        prepParams.stage=stage;
        vkCmdPushConstants(target,jointPrep.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(prepParams),&prepParams);
        vkCmdDispatch(target,width,rows,1);
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&barrier,0,NULL,0,NULL);
    }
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
