// SPDX-License-Identifier: Apache-2.0
#include "SceneSDFPairs.h"
#include "PxContact.h"

namespace physx { namespace vk {
SceneSDFPairs::~SceneSDFPairs()
{
    metadata.destroy(queue.device);
    changes.destroy(queue.device);
}

bool SceneSDFPairs::allocate(Buffer& buffer,VkDeviceSize bytes)
{
    if(buffer.size>=bytes) return true;
    const VkDeviceSize limit=queue.ctx.properties.limits.maxStorageBufferRange;
    Buffer next;
    // Both the per-manager locations and the change packet are consumed by the host.
    if(bytes>limit || !next.create(queue.ctx,PxMin(limit,bytes+bytes/2),true,false,true))
    {
        next.destroy(queue.device);
        return false;
    }
    buffer.destroy(queue.device);
    buffer=next;
    return true;
}

bool SceneSDFPairs::begin(PxU32 count,PxU32 coreCount)
{
    if(coreCount>count || !meshes.begin(count-coreCount) || !cores.reset(coreCount)) return false;
    if(!count) { patchCount=pointCount=0; return true; }
    return allocate(metadata,sizeof(Header)+VkDeviceSize(count)*sizeof(SdfLocation)) &&
           allocate(changes,ContactChanges::bytes(count)) &&
           (events.pipeline || events.init());
}

bool SceneSDFPairs::run(SceneSDF& atlas,SceneMeshes& geometry,const SceneShapeCache& poses,
                        const Buffer& materials,PxU32 slots,float length)
{
    const PxU32 count=managers();
    const bool fields=meshes.managerCount()!=0;
    if(!count) return true;
    // Only edited batches need the original per-point normals. Treat the
    // previous frame's counts as hints and retry with exact sizes on demand.
    const bool edits=meshes.hasEdits();
    // Small changes in the emitted manifold should not require another
    // submission. Round the capacity hints only, never the published counts.
    const PxU32 p=PxMax(count,patchCount),n=PxMax(count,pointCount);
    const PxU32 patchHint=fields && p<65536u ? (p+63u)&~63u : p;
    const PxU32 pointHint=fields && n<65536u ? (n+255u)&~255u : n;
    if(!stream.reserve(count,patchHint,pointHint,edits) &&
       ((patchHint==p && pointHint==n) || !stream.reserve(count,p,n,edits)) &&
       !stream.reserve(count,0,0,edits)) return false;
    patchCount=pointCount=0;
    const PxU32 initial=PxMin(65536u,meshes.rootCount());
    if(fields && !queue.pipeline && !queue.reserve(initial,initial)) return false;
    ComputePass& pass=fields ? static_cast<ComputePass&>(queue) : cores.owner();
    const auto& header=*static_cast<const Header*>(metadata.mapped);
    bool assemble=true,rootRetry=false,emitOnly=false;
    for(;;)
    {
        if(!pass.begin()) return false;
        auto cmd=pass.cmd;
        if(assemble)
        {
            if((fields && !atlas.recordAtlas(cmd)) || !geometry.record(cmd)) return false;
            if(fields && !meshes.record(cmd,geometry,poses,atlas.fields(),atlas.fieldSlots())) return false;
            if(cores.size() && !cores.record(cmd,geometry,poses)) return false;
        }
        if(rootRetry && !meshes.retryRoots(cmd,geometry,atlas.fields(),header.queue)) return false;
        if(fields && !emitOnly && (!meshes.traverse(cmd,queue,atlas.fields(),atlas.fieldSlots()) ||
           !reduced.record(cmd,meshes,queue,length))) return false;
        if(!stream.record(cmd,meshes,queue,reduced,materials,slots,&cores)) return false;
        events.recordSdf(cmd,stream.result(),changes,count);
        const VkBufferCopy a={0,0,sizeof(SdfQueueStatus)};
        const VkBufferCopy b={0,sizeof(SdfQueueStatus),sizeof(SdfContactStatus)+VkDeviceSize(count)*sizeof(SdfLocation)};
        if(fields) vkCmdCopyBuffer(cmd,queue.statusBuffer().handle,metadata.handle,1,&a);
        vkCmdCopyBuffer(cmd,stream.result().handle,metadata.handle,1,&b);
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        if(!pass.finish()) return false;
        if(fields && assemble) atlas.publishAtlas();
        assemble=false;
        rootRetry=fields && header.queue.error==SdfQueueStatus::eROOT_OVERFLOW;
        if(rootRetry) continue;
        if(fields && header.queue.error)
        {
            if(!queue.grow(header.queue,true)) return false;
            continue;
        }
        if(!header.contacts.error) break;
        if(!stream.grow(header.contacts)) return false;
        emitOnly=true;
    }
    if(header.contacts.published!=count) return false;
    patchCount=header.contacts.requiredPatches;
    pointCount=header.contacts.requiredPoints;
    const auto& h=*static_cast<const ContactChangeHeader*>(changes.mapped);
    return !h.status && h.pairs==count && h.points==pointCount;
}

void SceneSDFPairs::copyReports(VkCommandBuffer cmd,const Buffer& reports,VkDeviceSize offset) const
{
    if(!patchCount) return;
    const VkBufferCopy copies[]={{stream.patchOffset(),offset,64ull*patchCount},
        {stream.pointOffset(),offset+64ull*patchCount,16ull*pointCount}};
    vkCmdCopyBuffer(cmd,stream.result().handle,reports.handle,2,copies);
}

bool SceneSDFPairs::bind(PxsContactManagerOutput* outputs,const PxU32* slots,PxU8* reports) const
{
    PxU32 p=0,n=0;
    for(PxU32 i=0;i<managers();++i)
    {
        const auto& r=location(i);
        if(r.manager!=slots[i] || r.patch!=p || r.firstPoint!=n || r.patches>128 || r.patches>patchCount-p ||
           r.points>pointCount-n || r.points<r.patches || r.points>6*r.patches || ((r.state>>8)&255)!=r.patches ||
           ((r.state>>16)&3)!=(r.points ? 2u : 1u)) return false;
        auto& out=outputs[slots[i]];
        PxMemCopy(&out.allflagsStart,&r.state,sizeof(r.state));
        out.nbContacts=PxU16(r.points);
        out.contactPatches=r.points ? reports+sizeof(PxContactPatch)*p : nullptr;
        out.contactPoints=r.points ? reports+sizeof(PxContactPatch)*patchCount+sizeof(PxContact)*n : nullptr;
        out.contactForces=nullptr;
        p+=r.patches;
        n+=r.points;
    }
    return p==patchCount && n==pointCount;
}
} }
