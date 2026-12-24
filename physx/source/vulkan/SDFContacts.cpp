// SPDX-License-Identifier: Apache-2.0
#include "SDFContacts.h"
#include "CoreMesh.h"
#include "PxContact.h"

namespace physx { namespace vk {
bool SDFContacts::reserve(PxU32 n,PxU32 patches,PxU32 points,bool edits)
{
    static_assert(sizeof(PxContactPatch)==64 && sizeof(PxContact)==16 &&
                  offsetof(PxContactPatch,startContactIndex)==44 && offsetof(PxContactPatch,materialIndex0)==50,
                  "SDF contact ABI");
    const auto bytes=16+64ull*n+16*((VkDeviceSize(n)+127)/128)+64ull*patches+
                     (edits ? 32ull : 16ull)*points+16*((VkDeviceSize(points)+3)/4);
    if(!n || n>PX_MAX_U32/768 || bytes>ctx.properties.limits.maxStorageBufferRange) return false;
    if(!pipeline)
    {
        static const PxU32 code[]={
#include "SDFContacts.inl"
        };
        if(pool || !create(code,sizeof(code),sizeof(Params),4,extra,2)) return false;
    }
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
    count=n;
    patchCapacity=patches;
    pointCapacity=points;
    normals=edits;
    return true;
}

bool SDFContacts::grow(const SdfContactStatus& status)
{
    const PxU32 allowed=SdfContactStatus::ePATCH_SPACE|SdfContactStatus::ePOINT_SPACE;
    if(status.published || !status.error || (status.error&~allowed) ||
       status.requiredPatches>128*count || status.requiredPoints>6*status.requiredPatches ||
       status.requiredPoints<status.requiredPatches ||
       (patchCapacity>=status.requiredPatches && pointCapacity>=status.requiredPoints)) return false;
    // The scan reports both exact sizes even if only one region ran out.
    // Repartition the same allocation before growing it. Combining the
    // maxima of two frames can needlessly exceed maxStorageBufferRange.
    return reserve(count,status.requiredPatches,status.requiredPoints,normals);
}

bool SDFContacts::record(VkCommandBuffer target,const SDFMeshes& meshes,const SDFQueue& queue,
                         const SDFPatches& patches,const Buffer& materials,PxU32 materialCount,const CoreMesh* cores)
{
    if(meshes.managerCount()+(cores ? cores->size() : 0)!=count) return false;
    if(meshes.managerCount() && (!meshes.ready(ctx) || (meshes.hasEdits() && !normals) ||
       &queue.ctx!=&ctx || &patches.ctx!=&ctx || !patches.resultBytes())) return false;
    return record(target,{patches.result(),meshes.pairBuffer(),queue.contacts(),
                          materials,meshes.pairCount(),materialCount,cores});
}

bool SDFContacts::record(VkCommandBuffer target,const SdfContactInput& in)
{
    const PxU32 coreCount=in.cores ? in.cores->size() : 0;
    if(!target || !count || coreCount>count || !in.materialCount || !in.materials.handle ||
       in.materials.handle==output.handle || in.materials.size>ctx.properties.limits.maxStorageBufferRange ||
       in.materials.size<VkDeviceSize(in.materialCount)*sizeof(PrimitiveMaterial)) return false;
    const PxU32 fields=count-coreCount;
    const auto prefix=sizeof(SdfPatchStatus)+VkDeviceSize(fields)*sizeof(SdfManifold);
    if(fields)
    {
        if(in.directions<fields || in.directions>2*fields ||
           in.descriptors.size<VkDeviceSize(in.directions)*(sizeof(SdfPair)+sizeof(SdfSource))+
                               VkDeviceSize(fields)*sizeof(SdfFrame) ||
           in.hits.size<sizeof(SdfHit) || in.patches.size<prefix) return false;
        const Buffer* sources[]={&in.patches,&in.descriptors,&in.hits,&in.materials};
        for(unsigned i=0;i<4;i++)
        {
            if(!sources[i]->handle || sources[i]->size>ctx.properties.limits.maxStorageBufferRange ||
               sources[i]->handle==output.handle) return false;
            for(unsigned j=0;j<i;j++) if(sources[i]->handle==sources[j]->handle) return false;
        }
        const Buffer* streams[]={&in.patches,&in.descriptors,&in.materials,&output};
        updateBindings(streams,4);
        streams[2]=&in.hits;
        updateBindings(streams,4,extra[0]);
    }
    if(coreCount)
    {
        const auto& cores=in.cores->result();
        if(&in.cores->ctx!=&ctx || !cores.handle || cores.size<VkDeviceSize(coreCount)*CoreMesh::stride ||
           cores.handle==in.materials.handle || cores.handle==output.handle) return false;
        const Buffer* streams[]={&cores,&cores,&in.materials,&output};
        updateBindings(streams,4,extra[1]);
    }
    const auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const auto transfer=VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT;
    auto order=[&]() { vkCmdPipelineBarrier(target,compute|transfer,compute|transfer,0,1,&b,0,nullptr,0,nullptr); };
    vkCmdFillBuffer(target,output.handle,0,sizeof(SdfContactStatus),0);
    if(pointCapacity) vkCmdFillBuffer(target,output.handle,forceOffset(),normalOffset()-forceOffset(),0);
    order();
    Params p={0,0,count,in.directions,in.materialCount,fields ? PxU32((in.patches.size-prefix)/sizeof(SdfPatch)) : 0,
              PxU32(in.hits.size/sizeof(SdfHit)),(count+127)/128,patchCapacity,pointCapacity,
              PxU32(patchOffset()/4),PxU32(pointOffset()/4),normals ? PxU32(normalOffset()/4) : 0,fields};
    auto dispatch=[&](PxU32 stage,PxU32 n,VkDescriptorSet table)
    {
        bind(target,table);
        p.stage=stage;
        const PxU32 height=(n+65534)/65535;
        p.width=(n+height-1)/height;
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,p.width,height,1);
        order();
    };
    // Core jobs use their own immutable manifold buffer. Only the compact
    // location scan, limits and solver reports span both input formats.
    if(coreCount) dispatch(4,(coreCount+127)/128,extra[1]);
    const VkDescriptorSet first=fields ? set : extra[1];
    dispatch(0,p.groups,first);
    dispatch(1,1,first);
    if(fields) dispatch(2,fields,extra[0]);
    if(coreCount) dispatch(5,coreCount,extra[1]);
    dispatch(3,1,first);
    return true;
}
} }
