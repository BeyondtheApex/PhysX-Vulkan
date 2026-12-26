// SPDX-License-Identifier: Apache-2.0
#include "SDFTriangles.h"

namespace physx { namespace vk {
bool SDFTriangles::init()
{
    if(pipeline) return true;
    if(team)
    {
        static const PxU32 code[]={
#include "SDFTeamTriangles.inl"
        };
        return !pool && create(code,sizeof(code),sizeof(Params),4);
    }
    if(modifiable)
    {
        static const PxU32 edit[]={
#include "SDFEditTriangles.inl"
        };
        return !pool && create(edit,sizeof(edit),sizeof(Params),4);
    }
    static const PxU32 code[]={
#include "SDFTriangles.inl"
    };
    return !pool && create(code,sizeof(code),sizeof(Params),4);
}

bool SDFTriangles::prepare(const Buffer& atlas,PxU32 slots,const Buffer& jobs,PxU32 count,
                           const Buffer& pairs,PxU32 pairCount,const Buffer& output)
{
    if(!slots || !pairCount || atlas.size<(VkDeviceSize(slots)+1)*4 ||
       jobs.size<VkDeviceSize(count)*sizeof(SdfTriangle) || pairs.size<VkDeviceSize(pairCount)*sizeof(SdfPair)) return false;
    const Buffer* buffers[]={&atlas,&jobs,&pairs,&output};
    for(unsigned i=0;i<4;i++)
    {
        if(!buffers[i]->handle || buffers[i]->size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(unsigned j=0;j<i;j++) if(buffers[i]->handle==buffers[j]->handle) return false;
    }
    if(!init()) return false;
    updateBindings(buffers,4);
    return true;
}

bool SDFTriangles::record(VkCommandBuffer target,const Buffer& atlas,PxU32 slots,
                          const Buffer& jobs,PxU32 count,const Buffer& pairs,PxU32 pairCount,const Buffer& output)
{
    if(!target || !count || output.size<VkDeviceSize(count)*sizeof(SdfCandidate) ||
       !prepare(atlas,slots,jobs,count,pairs,pairCount,output)) return false;
    const PxU32 batch=team ? 1u : 128u;
    const PxU32 groups=(count+batch-1)/batch,height=(groups+65534)/65535,width=(groups+height-1)/height;
    Params params={count,pairCount,slots,width*batch,0,0};
    bind(target);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(target,width,height,1);
    return true;
}
} }
