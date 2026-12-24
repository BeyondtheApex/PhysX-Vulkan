// SPDX-License-Identifier: Apache-2.0
#include "VolumeRigid.h"

namespace physx { namespace vk {
void VolumeRigid::dispatch(VkCommandBuffer target,PxU32 stage,PxU32 count,Kind kind)
{
    const PxU32 widthPerGroup=kind>=Capsule?64:128;
    const PxU32 groups=(count+widthPerGroup-1)/widthPerGroup,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    args.stage=stage;
    args.row=width*widthPerGroup;
    ComputePass* passes[Count]={this,&spheres,&capsules,&boxes};
    auto& pass=*passes[kind];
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
    bool active[Count]={};
    for(const auto& s:shapes)
    {
        active[s.kind]=true;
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
    static_assert(sizeof(Push)==112,"VolumeRigid push layout");
    const Buffer* buffers[]={&model,&state,&work,&contacts};
    updateBindings(buffers,4);
    static const PxU32 sphereCode[]={
#include "VolumeSphere.inl"
    };
    static const PxU32 capsuleCode[]={
#include "VolumeCapsule.inl"
    };
    static const PxU32 boxCode[]={
#include "VolumeBox.inl"
    };
    auto bind=[&](Kind kind,ComputePass& pass,const PxU32* shader,PxU32 size)
    {
        if(!active[kind]) return true;
        if(!pass.pipeline && !pass.create(shader,size,sizeof(args),4)) return false;
        pass.updateBindings(buffers,4);
        return true;
    };
    if(!bind(Sphere,spheres,sphereCode,sizeof(sphereCode)) ||
       !bind(Capsule,capsules,capsuleCode,sizeof(capsuleCode)) ||
       !bind(Box,boxes,boxCode,sizeof(boxCode))) return false;
    vkCmdFillBuffer(target,contacts.handle,0,16,0);
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
    // Match the primitive batches used by the upstream narrow phase.
    // Island traversal order can change when filters or actors are edited.
    for(PxU32 group=0;group<Count;++group)
    for(const auto& s:shapes)
    {
        if(s.kind!=group) continue;
        args={p.n,p.tets,p.m,p.collisionTets,p.entries,0,0,slots,s.begin,s.count,s.mode,p.dt,
              s.originDistance,s.rotation,s.friction,s.bias,s.rest,s.radius,s.extents};
        dispatch(target,0,s.count,s.kind);
    }
    return true;
}

void VolumeRigid::solve(VkCommandBuffer target)
{
    dispatch(target,1,args.slots);
    dispatch(target,2,args.slots);
}
} }
