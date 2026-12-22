// SPDX-License-Identifier: Apache-2.0
#include "PrimitiveNphase.h"
#include "TgsFrameData.h"

namespace physx { namespace vk {
namespace {
struct PrimitiveParams
{
    PxU32 pairs,shapes,materials,transforms;
    PxU32 rowSize,stage,bodyCapacity,remapOffset,previousPairs,pointLimit;
    PxU32 planePairs,oldPlanePairs,planeScratch;
    float lengthScale;
    PxU32 hullBase,hullRecords,hullPlanePairs,hullJobs;
};
}
bool PrimitiveNphase::init()
{
    static const PxU32 code[] = {
#include "PrimitiveNphase.inl"
    };
    static const PxU32 boxCode[] = {
#include "BoxNphase.inl"
    };
    static const PxU32 planeCode[] = {
#include "BoxPlaneNphase.inl"
    };
    static const PxU32 hullPlaneCode[] = {
#include "HullPlaneNphase.inl"
    };
    return hullPlanes.create(hullPlaneCode,sizeof(hullPlaneCode),sizeof(PrimitiveParams),4) &&
           planes.create(planeCode,sizeof(planeCode),sizeof(PrimitiveParams),4) &&
           create(code,sizeof(code),sizeof(PrimitiveParams),4) && changes.init() &&
           boxes.create(boxCode,sizeof(boxCode),sizeof(PrimitiveParams),4);
}
bool PrimitiveNphase::record(VkCommandBuffer target,const PrimitiveStream& s)
{
    const Buffer* buffers[]={&s.input,&s.poses,&s.contacts,&s.status,s.changes,s.reports};
    const PxU32 oldPairs=s.remap ? s.previousPairs : s.pairs;
    if(!target || !s.status.handle || s.status.size<s.statusBytes() || (!s.remap && s.previousPairs) ||
       (s.changes && (!s.changes->handle || s.changes->size<ContactChanges::bytes(s.pairs))) ||
       (s.pointLimit!=2 && s.pointLimit!=6) ||
       s.hullPlanePairs>s.planePairs || (s.hullPlanePairs && !s.hullRecords) ||
       (s.planePairs && (s.pointLimit!=6 || s.planePairs>s.pairs || !(s.lengthScale>0) || !PxIsFinite(s.lengthScale))) ||
       (s.previousPlanePairs && (!s.planePairs || s.previousPlanePairs>oldPairs ||
            s.contacts.size<primitiveContactBytes(oldPairs,6,s.previousPlanePairs))) ||
       (s.reports && (!s.changes || s.reports->size<ContactChanges::reportBytes(s.pairs,s.pointLimit)))) return false;
    for(PxU32 i=0;i<4+PxU32(s.changes!=NULL)+PxU32(s.reports!=NULL);++i)
    {
        if(s.pairs && (!buffers[i]->handle || buffers[i]->size>ctx.properties.limits.maxStorageBufferRange)) return false;
        for(PxU32 j=0;j<i;++j)
            if(buffers[i]->handle && buffers[i]->handle==buffers[j]->handle) return false;
    }
    const PxU64 bytes=PxU64(s.pairs)*sizeof(PrimitivePair)+PxU64(s.shapes)*sizeof(PrimitiveShape)+
                      PxU64(s.materials)*sizeof(PrimitiveMaterial)+
                      (s.bodyCapacity ? PxU64(s.transforms)*sizeof(PrimitiveInstance) : 0);
    const PxU64 poseBytes=s.bodyCapacity ? PxU64(s.bodyCapacity)*sizeof(TgsBodySim) :
                                         PxU64(s.transforms)*sizeof(PrimitiveTransform);
    const PxU64 remapBytes=s.remap ? ((PxU64(s.pairs)*sizeof(PrimitiveRemap)+15)&~PxU64(15)) : 0;
    const PxU64 hullBase=bytes+remapBytes;
    if(s.pairs && (!s.shapes || !s.materials || !s.transforms || s.input.size<hullBase+PxU64(s.hullRecords)*16 ||
       s.poses.size<poseBytes ||
       s.contacts.size<s.contactBytes() ||
       s.contacts.size<PxU64(s.previousPairs)*sizeof(PrimitiveContact))) return false;
    VkMemoryBarrier dep={};
    dep.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    const auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,copy=VK_PIPELINE_STAGE_TRANSFER_BIT;
    dep.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    dep.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(target,compute|copy,copy,0,1,&dep,0,NULL,0,NULL);
    vkCmdFillBuffer(target,s.status.handle,0,s.statusBytes(),0);
    if(!s.pairs && s.changes) vkCmdFillBuffer(target,s.changes->handle,0,sizeof(ContactChangeHeader),0);
    dep.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(target,compute|copy,compute,0,1,&dep,0,NULL,0,NULL);
    if(!s.pairs) return true;
    updateBindings(buffers,4);
    bind(target);
    const PxU32 groups=(s.pairs+127)/128,rows=(groups+65534)/65535;
    const PxU32 width=(groups+rows-1)/rows;
    PrimitiveParams params={s.pairs,s.shapes,s.materials,s.transforms,width*128,0,s.bodyCapacity,
                            s.remap ? PxU32(bytes/16) : 0,s.previousPairs,s.pointLimit,
                            s.planePairs,s.previousPlanePairs,1+(s.remap ? s.pairs+(s.previousPairs+31)/32 : 0),
                            s.lengthScale,PxU32(hullBase/16),s.hullRecords,s.hullPlanePairs,
                            s.hullPlanePairs ? PxU32(s.statusBytes()/4)-s.hullPlanePairs-1 : 0};
    dep.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    for(;params.stage<2;++params.stage)
    {
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(target,width,rows,1);
        vkCmdPipelineBarrier(target,compute,compute,0,1,&dep,0,NULL,0,NULL);
    }
    if(s.pointLimit==6)
    {
        boxes.updateBindings(buffers,4);
        boxes.bind(target);
        vkCmdPushConstants(target,boxes.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(target,width,rows,1);
        vkCmdPipelineBarrier(target,compute,compute,0,1,&dep,0,NULL,0,NULL);
    }
    if(s.planePairs)
    {
        planes.updateBindings(buffers,4);
        planes.bind(target);
        vkCmdPushConstants(target,planes.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(target,width,rows,1);
        vkCmdPipelineBarrier(target,compute,compute,0,1,&dep,0,NULL,0,NULL);
    }
    if(s.hullPlanePairs)
    {
        // The validation pass compacts just the mesh-plane jobs. Each
        // workgroup owns one job, irrespective of the device subgroup size.
        const PxU32 jobRows=(s.hullPlanePairs+65534)/65535;
        params.rowSize=(s.hullPlanePairs+jobRows-1)/jobRows;
        hullPlanes.updateBindings(buffers,4);
        hullPlanes.bind(target);
        vkCmdPushConstants(target,hullPlanes.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(target,params.rowSize,jobRows,1);
        vkCmdPipelineBarrier(target,compute,compute,0,1,&dep,0,NULL,0,NULL);
    }
    if(s.changes) changes.record(target,s);
    return true;
}
} }
