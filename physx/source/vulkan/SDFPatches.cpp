// SPDX-License-Identifier: Apache-2.0
#include "SDFPatches.h"

namespace physx { namespace vk {
bool SDFPatches::init()
{
    if(pipeline) return true;
    static const PxU32 code[]={
#include "SDFPatches.inl"
    };
    return !pool && create(code,sizeof(code),sizeof(Params),4);
}

bool SDFPatches::record(VkCommandBuffer target,const SDFMeshes& meshes,const SDFQueue& queue,float length)
{
    return &queue.ctx==&ctx && meshes.ready(ctx) &&
           record(target,queue.statusBuffer(),queue.contacts(),meshes.pairBuffer(),
                  meshes.managerCount(),meshes.pairCount(),length);
}

bool SDFPatches::record(VkCommandBuffer target,const Buffer& status,const Buffer& hits,const Buffer& pairs,
                        PxU32 managers,PxU32 directions,float length)
{
    used=0;
    const auto limit=ctx.properties.limits.maxStorageBufferRange;
    if(!target || !managers || directions<managers || VkDeviceSize(directions)>2*VkDeviceSize(managers) ||
       !PxIsFinite(length) || length<=0 || status.size<sizeof(SdfQueueStatus) || hits.size<sizeof(SdfHit) ||
       pairs.size<VkDeviceSize(directions)*(sizeof(SdfPair)+sizeof(SdfSource))+
                  VkDeviceSize(managers)*sizeof(SdfFrame)) return false;
    const Buffer* streams[]={&status,&hits,&pairs,&output};
    for(unsigned i=0;i<3;i++)
    {
        if(!streams[i]->handle || streams[i]->size>limit || streams[i]->handle==output.handle) return false;
        for(unsigned j=0;j<i;j++) if(streams[i]->handle==streams[j]->handle) return false;
    }
    const PxU32 maxHits=PxU32(hits.size/sizeof(SdfHit));
    const auto capacity=PxMin<VkDeviceSize>(128*VkDeviceSize(managers),maxHits);
    const auto bytes=sizeof(SdfPatchStatus)+VkDeviceSize(managers)*sizeof(SdfManifold)+capacity*sizeof(SdfPatch);
    if(bytes>limit || !init()) return false;
    if(output.size<bytes)
    {
        Buffer next;
        if(!next.create(ctx,bytes,false))
        {
            next.destroy(device);
            return false;
        }
        output.destroy(device);
        output=next;
    }
    used=bytes;
    updateBindings(streams,4);
    bind(target);
    const PxU32 height=(managers+65534)/65535,width=(managers+height-1)/height;
    Params p={managers,directions,width,PxU32(capacity),0,maxHits,1.e-5f*length};
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT;
    for(;p.stage<2;++p.stage)
    {
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,p.stage ? 1 : width,p.stage ? 1 : height,1);
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
    }
    return true;
}
} }
