// SPDX-License-Identifier: Apache-2.0
#include "PrimitiveNphase.h"
#include "TgsFrameData.h"

namespace physx { namespace vk {
namespace {
struct PrimitiveParams
{
    PxU32 pairs,shapes,materials,transforms;
    PxU32 rowSize,stage,bodyCapacity,remapOffset,previousPairs,pointLimit;
    PxU32 pcmPairs,oldPcmPairs,pcmScratch;
    float lengthScale;
    PxU32 hullBase,hullRecords,hullPairs,hullJobs,polyPairs,averagePoint,corePairs,coreJobs;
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
    static const PxU32 boxPcmCode[] = {
#include "BoxPcmNphase.inl"
    };
    static const PxU32 hullPcmCode[] = {
#include "HullPcmNphase.inl"
    };
    static const PxU32 polyCode[] = {
#include "PolyNphase.inl"
    };
    return poly.create(polyCode,sizeof(polyCode),sizeof(PrimitiveParams),4) &&
           hullPcm.create(hullPcmCode,sizeof(hullPcmCode),sizeof(PrimitiveParams),4) &&
           pcm.create(boxPcmCode,sizeof(boxPcmCode),sizeof(PrimitiveParams),4) &&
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
       (s.corePairs && (s.pointLimit!=6 || PxU64(s.corePairs)+s.pcmPairs>s.pairs)) ||
       s.polyPairs>s.hullPairs || s.hullPairs>s.pcmPairs || (s.hullPairs && !s.hullRecords) ||
       (s.pcmPairs && (s.pointLimit!=6 || s.pcmPairs>s.pairs || !(s.lengthScale>0) || !PxIsFinite(s.lengthScale))) ||
       (s.previousPcmPairs && (!s.pcmPairs || s.previousPcmPairs>oldPairs ||
            s.contacts.size<primitiveContactBytes(oldPairs,6,s.previousPcmPairs))) ||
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
    const PxU32 hullJobs=PxU32(s.statusBytes()/4)-(s.hullPairs ? s.hullPairs+2 : 0);
    PrimitiveParams params={s.pairs,s.shapes,s.materials,s.transforms,width*128,0,s.bodyCapacity,
                            s.remap ? PxU32(bytes/16) : 0,s.previousPairs,s.pointLimit,
                            s.pcmPairs,s.previousPcmPairs,1+(s.remap ? s.pairs+(s.previousPairs+31)/32 : 0),
                            s.lengthScale,PxU32(hullBase/16),s.hullRecords,s.hullPairs,
                            hullJobs,s.polyPairs,PxU32(s.averagePoint),s.corePairs,
                            s.corePairs ? hullJobs-s.corePairs-1 : 0};
    dep.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    for(;params.stage<2;++params.stage)
    {
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(target,width,rows,1);
        vkCmdPipelineBarrier(target,compute,compute,0,1,&dep,0,NULL,0,NULL);
    }
    if(s.corePairs)
    {
        // Allocate the EPA pipeline only for scenes which use core pairs.
        // Ordinary primitive kernels need no EPA vertex or face storage.
        static const PxU32 code[]={
#include "CoreNphase.inl"
        };
        if(!cores.pipeline && !cores.create(code,sizeof(code),sizeof(PrimitiveParams),4)) return false;
        cores.updateBindings(buffers,4);
        cores.bind(target);
        const PxU32 coreGroups=(s.corePairs+127)/128,coreRows=(coreGroups+65534)/65535;
        const PxU32 coreWidth=(coreGroups+coreRows-1)/coreRows;
        PrimitiveParams coreParams=params;
        coreParams.rowSize=coreWidth*128;
        vkCmdPushConstants(target,cores.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(coreParams),&coreParams);
        vkCmdDispatch(target,coreWidth,coreRows,1);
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
    if(s.pcmPairs)
    {
        pcm.updateBindings(buffers,4);
        pcm.bind(target);
        vkCmdPushConstants(target,pcm.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(target,width,rows,1);
        vkCmdPipelineBarrier(target,compute,compute,0,1,&dep,0,NULL,0,NULL);
    }
    for(PxU32 kind=0;kind<2;++kind)
    {
        // The validation pass compacts just the convex mesh jobs. Each
        // workgroup owns one job, irrespective of the device subgroup size.
        const PxU32 jobs=kind ? s.polyPairs : s.hullPairs-s.polyPairs;
        if(!jobs) continue;
        const PxU32 jobRows=(jobs+65534)/65535;
        params.rowSize=(jobs+jobRows-1)/jobRows;
        ComputePass& pass=kind ? poly : hullPcm;
        pass.updateBindings(buffers,4);
        pass.bind(target);
        vkCmdPushConstants(target,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(target,params.rowSize,jobRows,1);
        vkCmdPipelineBarrier(target,compute,compute,0,1,&dep,0,NULL,0,NULL);
    }
    if(s.changes) changes.record(target,s);
    return true;
}
} }
