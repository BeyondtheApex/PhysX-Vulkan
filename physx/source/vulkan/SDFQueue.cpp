// SPDX-License-Identifier: Apache-2.0
#include "SDFQueue.h"

namespace physx { namespace vk {
namespace {
constexpr PxU32 header=sizeof(SdfQueueStatus)/4;
VkDeviceSize groups(VkDeviceSize n) { return (n+127)/128; }
VkDeviceSize scratchWords(VkDeviceSize n)
{
    // Current candidates, next (root,sub) keys, block and tile totals.
    return header+14*n+3*(groups(n)+groups(groups(n)));
}
void order(VkCommandBuffer cmd)
{
    const VkPipelineStageFlags compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const VkPipelineStageFlags indirect=VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|
                    VK_ACCESS_INDIRECT_COMMAND_READ_BIT|VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd,compute|indirect,compute|indirect|VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
}

SDFQueue::~SDFQueue()
{
    work.destroy(device);
    hits.destroy(device);
}

bool SDFQueue::reserve(PxU32 frontier,PxU32 contacts)
{
    const auto limit=ctx.properties.limits.maxStorageBufferRange;
    const VkDeviceSize bytes=scratchWords(frontier)*4;
    const VkDeviceSize payload=VkDeviceSize(PxMax(contacts,1u))*sizeof(SdfHit);
    if(!frontier || bytes>limit || payload>limit) return false;
    if(!pipeline)
    {
        static const PxU32 code[]={
#include "SDFQueue.inl"
        };
        if(pool || !create(code,sizeof(code),sizeof(Params),4)) return false;
    }
    Buffer next,output;
    if((work.size<bytes && !next.create(ctx,bytes,false,true)) ||
       (hits.size<payload && !output.create(ctx,payload,false)))
    {
        next.destroy(device);
        output.destroy(device);
        return false;
    }
    if(next.handle) { work.destroy(device); work=next; }
    if(output.handle) { hits.destroy(device); hits=output; }
    capacity=frontier;
    hitCapacity=contacts;
    return true;
}

bool SDFQueue::grow(const SdfQueueStatus& status,bool anticipate)
{
    const PxU32 flags=SdfQueueStatus::eWORK_OVERFLOW|SdfQueueStatus::eHIT_OVERFLOW;
    if(!status.error || (status.error&~flags) || status.published ||
       (status.requiredWork<=capacity && status.requiredHits<=hitCapacity)) return false;
    const PxU32 n=PxMax(status.requiredWork,capacity),k=PxMax(status.requiredHits,hitCapacity);
    // A work overflow truncates traversal. Both the next frontier and
    // its hits are unknown until the next complete pass. For small scenes
    // grow in 2048-entry pages, keeping one extra page for a moving mesh.
    // Above the bound use the exact demand. Failure retries without slack.
    if(anticipate && n<65536u && k<65536u)
    {
        const auto padded=[](PxU32 value) {
            return PxMin(65536u,((value+2047u)&~2047u)+2048u);
        };
        const PxU32 frontier=n>capacity ? padded(n) : n;
        const PxU32 contacts=k>hitCapacity ? padded(k) : k;
        if(reserve(frontier,PxMax(contacts,n>capacity ? frontier : 0u))) return true;
    }
    return reserve(n,k);
}

bool SDFQueue::record(VkCommandBuffer target,const Buffer& atlas,PxU32 slots,
                      const Buffer& roots,PxU32 count,const Buffer& pairs,PxU32 pairCount,PxU32 countWord,PxU32 kernels)
{
    if(!target || !capacity || (countWord && countWord>=pairs.size/4) || hits.handle==atlas.handle || hits.handle==pairs.handle ||
       hits.handle==roots.handle || !kernels || (kernels&~PxU32(eREGULAR|eMODIFIABLE)) ||
       ((kernels&eREGULAR) && !teams.prepare(atlas,slots,roots,count,pairs,pairCount,work)) ||
       ((kernels&eREGULAR) && !triangles.prepare(atlas,slots,roots,count,pairs,pairCount,work)) ||
       ((kernels&eMODIFIABLE) && !edited.prepare(atlas,slots,roots,count,pairs,pairCount,work))) return false;
    const Buffer* bindings[]={&atlas,&work,&hits,&pairs};
    updateBindings(bindings,4);
    const PxU32 keys=header+12*capacity,blocks=keys+2*capacity,tiles=blocks+3*PxU32(groups(capacity));
    Params params={0,4,keys,blocks,tiles,capacity,hitCapacity,count,countWord};
    auto schedule=[&](PxU32 stage,bool indirect) {
        params.stage=stage;
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        if(indirect) vkCmdDispatchIndirect(target,work.handle,4*(params.level+(stage==2 ? 4 : 0)));
        else vkCmdDispatch(target,1,1,1);
        order(target);
    };
    bind(target);
    schedule(0,false);
    for(PxU32 level=0;level<SdfQueueStatus::eLEVELS;level++,params.level+=12)
    {
        // Queued dispatches read their width from the indirect command.
        // Reuse that push word to select the writers. Both keep the same
        // frontier indices, so no CPU partition or extra merge is needed.
        const SDFTriangles::Params p={count,pairCount,slots,kernels,params.level,keys};
        auto evaluate=[&](SDFTriangles& pass) {
            pass.bind(target);
            vkCmdPushConstants(target,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
            const PxU32 command=params.level+(&pass==&teams ? 8u : (&pass==&triangles ? 9u : 0u));
            vkCmdDispatchIndirect(target,work.handle,4*command);
            order(target);
        };
        if(kernels&eREGULAR)
        {
            evaluate(teams);
            evaluate(triangles);
        }
        if(kernels&eMODIFIABLE) evaluate(edited);
        bind(target);
        schedule(1,true);  // rank hit, child and near flags in each group
        schedule(2,true);  // rank groups in each tile
        schedule(3,false); // finish the scan and size the next dispatch
        schedule(4,true);  // emit contacts and next-level keys
    }
    return true;
}
} }
