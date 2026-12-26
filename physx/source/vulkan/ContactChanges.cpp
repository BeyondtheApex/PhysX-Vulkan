// SPDX-License-Identifier: Apache-2.0
#include "PrimitiveNphase.h"
#include "MeshMidphase.h"
#include "PxContact.h"
#include <cstddef>

namespace physx { namespace vk {
bool ContactChanges::init()
{
    static_assert(sizeof(PxContactPatch)==64 && sizeof(PxContact)==16 &&
                  offsetof(PxContactPatch,normal)==16 && offsetof(PxContactPatch,dynamicFriction)==32 &&
                  offsetof(PxContactPatch,startContactIndex)==44 && offsetof(PxContactPatch,nbContacts)==46 && offsetof(PxContactPatch,internalFlags)==48 &&
                  offsetof(PxContactPatch,materialIndex0)==50 && offsetof(PxContactPatch,materialIndex1)==52,
                  "contact report layout");
    static const PxU32 code[] = {
#include "ContactChanges.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4);
}

void ContactChanges::dispatch(VkCommandBuffer target,PxU32 stage,PxU32 count,PxU32 level,PxU32 parent)
{
    const PxU32 groups=(count+127)/128,rows=(groups+65534)/65535;
    const PxU32 width=(groups+rows-1)/rows;
    params.stage=stage;
    params.count=count;
    params.rowSize=width*128;
    params.level=level;
    params.parent=parent;
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(target,width,rows,1);
    VkMemoryBarrier dep={};
    dep.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    dep.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    dep.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,1,&dep,0,NULL,0,NULL);
}

void ContactChanges::record(VkCommandBuffer target,const PrimitiveStream& s)
{
    // PrimitiveNphase validates the complete allocation before touching the
    // persistent manager state. For zero pairs it clears the header itself.
    const Buffer* buffers[]={&s.contacts,&s.status,s.changes,s.reports ? s.reports : s.changes};
    updateBindings(buffers,4);
    bind(target);
    params.pairs=s.pairs;
    params.emitReports=PxU32(s.reports!=NULL);
    params.reserved=0;
    scan(target);
    // Use the scatter barrier to inspect the final bytes, not the input
    // used to construct them. No further writes to reports in this batch.
    if(s.verifyDeviceReports && s.reports) dispatch(target,3,s.pairs,0,0);
}

void ContactChanges::record(VkCommandBuffer target,const MeshStream& s)
{
    const Buffer* buffers[]={&s.candidates,&s.scratch,s.changes,s.changes};
    updateBindings(buffers,4);
    bind(target);
    params.pairs=s.pairs;
    params.emitReports=0;
    // Index of the first manager state vector. Zero selects primitive data.
    params.reserved=PxU32(s.history().offset/16)+52;
    scan(target);
}

void ContactChanges::recordSdf(VkCommandBuffer target,const Buffer& reports,Buffer& changes,PxU32 managers)
{
    const Buffer* buffers[]={&reports,&reports,&changes,&changes};
    updateBindings(buffers,4);
    bind(target);
    params.pairs=managers;
    params.emitReports=0;
    params.reserved=PX_MAX_U32;
    scan(target);
}

void ContactChanges::scan(VkCommandBuffer target)
{
    // A uint32 count has at most five base-128 digits. Offsets are words.
    PxU32 counts[6]={params.pairs},offsets[6]={0},depth=0;
    PxU32 next=PxU32(dataBytes(params.pairs)/4);
    while(counts[depth]>128)
    {
        dispatch(target,0,counts[depth],offsets[depth],next);
        counts[depth+1]=(counts[depth]+127)/128;
        offsets[++depth]=next;
        next+=counts[depth]*4;
    }
    // Root writes the exact touch/patch split and, for a single group,
    // directly scatters its entries. No global atomic append or spin wait.
    dispatch(target,1,counts[depth],offsets[depth],0);
    while(depth)
    {
        --depth;
        dispatch(target,2,counts[depth],offsets[depth],offsets[depth+1]);
    }
}
} }
