// SPDX-License-Identifier: Apache-2.0
#include "ScenePoses.h"

namespace physx { namespace vk {
void ScenePoses::begin()
{
    for(PxU32 id:used) indices[id]=PX_MAX_U32;
    used.clear();
    host.clear();
    resident.clear();
}

bool ScenePoses::collect(const SceneShapeCache& cache,PxU32 id,const PxTransform& pose,float distance)
{
    if(id>=0x40000000u || (id>=indices.size() &&
       !indices.resize(PxMax(id+1,PxMax(16u,indices.size()*2)),PX_MAX_U32))) return false;
    if(indices[id]!=PX_MAX_U32) return true;
    if(bytes()+sizeof(PrimitiveTransform)>gather.ctx.properties.limits.maxStorageBufferRange ||
       !append(used,id)) return false;
    const PxU32 index=cache.find(id);
    if(index!=PX_MAX_U32)
    {
        const auto& last=cache.result(index);
        // An SDK pose edit can leave bounds unchanged, e.g. rotating a
        // symmetric object. Test both pose fields independently of bounds.
        if(!std::memcmp(&last.rotation,&pose.q,sizeof(PxQuat)) &&
           !std::memcmp(last.position,&pose.p,sizeof(PxVec3)))
        {
            indices[id]=deviceBit|resident.size();
            return append(resident,Reference{index,distance});
        }
    }
    indices[id]=host.size();
    return append(host,PrimitiveTransform{{pose.q.x,pose.q.y,pose.q.z,pose.q.w},
                                         {pose.p.x,pose.p.y,pose.p.z,distance}});
}

bool ScenePoses::record(VkCommandBuffer target,const SceneShapeCache& cache,const Buffer& upload,const Buffer& poses)
{
    static_assert(sizeof(Reference)==8 && sizeof(PrimitiveTransform)==32,"pose stream layout");
    if(!count()) return true;
    if(!target || !upload.mapped || upload.size<uploadBytes() || !poses.handle || poses.size<bytes() ||
       poses.handle==upload.handle || poses.handle==cache.gpu.handle) return false;
    const VkDeviceSize hostBytes=VkDeviceSize(host.size())*sizeof(PrimitiveTransform);
    auto* packet=static_cast<PxU8*>(upload.mapped);
    const VkPipelineStageFlags gpu=VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(target,gpu,gpu,0,1,&barrier,0,nullptr,0,nullptr);
    if(hostBytes)
    {
        PxMemCopy(packet,host.begin(),size_t(hostBytes));
        const VkBufferCopy copy={0,0,hostBytes};
        vkCmdCopyBuffer(target,upload.handle,poses.handle,1,&copy);
    }
    if(resident.size())
    {
        if(!cache.published || !cache.gpu.handle || cache.gpu.size<VkDeviceSize(cache.active.size())*sizeof(RigidShapeResult)) return false;
        if(!gather.pipeline)
        {
            static const PxU32 code[]={
#include "ScenePoses.inl"
            };
            if(!gather.create(code,sizeof(code),sizeof(Params),3)) return false;
        }
        PxMemCopy(packet+hostBytes,resident.begin(),size_t(uploadBytes()-hostBytes));
        const Buffer* streams[]={&cache.gpu,&upload,&poses};
        gather.updateBindings(streams,3);
        gather.bind(target);
        // The transfer and gather write disjoint poses. Synchronize both
        // access types for implementations tracking the entire descriptor.
        if(hostBytes) vkCmdPipelineBarrier(target,gpu,gpu,0,1,&barrier,0,nullptr,0,nullptr);
        const PxU32 groups=(resident.size()+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
        const Params p={host.size(),resident.size(),width*128};
        vkCmdPushConstants(target,gather.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,width,height,1);
    }
    vkCmdPipelineBarrier(target,gpu,gpu,0,1,&barrier,0,nullptr,0,nullptr);
    return true;
}
} }
