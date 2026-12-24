// SPDX-License-Identifier: Apache-2.0
#include "VolumeRigid.h"

namespace physx { namespace vk {
void VolumeRigid::dispatch(VkCommandBuffer target,PxU32 stage,PxU32 count)
{
    const bool capsule=stage==0 && args.halfHeight>0;
    const PxU32 widthPerGroup=capsule?64:128;
    const PxU32 groups=(count+widthPerGroup-1)/widthPerGroup,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    args.stage=stage;
    args.row=width*widthPerGroup;
    auto& pass=capsule?capsules:(stage==0 && args.radius>0)?spheres:static_cast<ComputePass&>(*this);
    pass.bind(target);
    vkCmdPushConstants(target,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(args),&args);
    vkCmdDispatch(target,width,rows,1);
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}

bool VolumeRigid::prepare(VkCommandBuffer target,const Buffer& model,const Buffer& state,const Buffer& work,
                          const VolumeResponse::Push& p,const PxArray<Shape>& shapes,PxU32 capacity)
{
    PxU64 potential=0;
    bool hasSpheres=false,hasCapsules=false;
    for(const auto& s:shapes)
    {
        hasSpheres|=s.radius>0 && s.halfHeight==0;
        hasCapsules|=s.halfHeight>0;
        potential+=s.count;
    }
    if(!potential || !capacity) return false;
    const PxU32 slots=PxU32(PxMin(PxU64(capacity),potential));
    const PxU64 bytes=16+64ull*slots;
    if(bytes>ctx.properties.limits.maxStorageBufferRange) return false;
    if(contacts.size<bytes || !contacts.handle)
    {
        Buffer next;
        if(!next.create(ctx,bytes,false)) return false;
        contacts.destroy(device);
        contacts=next;
    }
    static const PxU32 code[]={
#include "VolumeRigid.inl"
    };
    if(!pipeline && !create(code,sizeof(code),sizeof(args),4)) return false;
    static_assert(sizeof(Push)==100,"VolumeRigid push layout");
    const Buffer* buffers[]={&model,&state,&work,&contacts};
    updateBindings(buffers,4);
    if(hasSpheres)
    {
        static const PxU32 sphereCode[]={
#include "VolumeSphere.inl"
        };
        if(!spheres.pipeline && !spheres.create(sphereCode,sizeof(sphereCode),sizeof(args),4)) return false;
        spheres.updateBindings(buffers,4);
    }
    if(hasCapsules)
    {
        static const PxU32 capsuleCode[]={
#include "VolumeCapsule.inl"
        };
        if(!capsules.pipeline && !capsules.create(capsuleCode,sizeof(capsuleCode),sizeof(args),4)) return false;
        capsules.updateBindings(buffers,4);
    }
    vkCmdFillBuffer(target,contacts.handle,0,16,0);
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
    // Match the primitive batches used by the upstream narrow phase.
    // Island traversal order can change when filters or actors are edited.
    for(PxU32 group=0;group<(hasCapsules?3u:hasSpheres?2u:1u);++group)
    for(const auto& s:shapes)
    {
        if((s.halfHeight>0?2u:s.radius>0?1u:0u)!=group) continue;
        args={p.n,p.tets,p.m,p.collisionTets,p.entries,0,0,slots,s.begin,s.count,s.mode,p.dt,
              s.originDistance,s.rotation,s.friction,s.bias,s.rest,s.radius,s.halfHeight};
        dispatch(target,0,s.count);
    }
    return true;
}

void VolumeRigid::solve(VkCommandBuffer target)
{
    dispatch(target,1,args.slots);
    dispatch(target,2,args.slots);
}
} }
