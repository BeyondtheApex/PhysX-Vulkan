// SPDX-License-Identifier: Apache-2.0
#include "TgsBodies.h"

namespace physx { namespace vk {
namespace {
void dependency(VkCommandBuffer cmd, VkPipelineStageFlags stage, VkAccessFlags writes)
{
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = writes;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,stage,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,NULL,0,NULL);
}
}

bool TgsBodies::init()
{
    static_assert(sizeof(Params)==48, "TGS body constants");
    static const PxU32 code[] = {
#include "TgsBodies.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4) && average.init();
}

bool TgsBodies::initialize(const AverageParams& p, const Buffer& velocities, const Buffer& refs, const Buffer& active,
                           const Buffer& bodies, const Buffer& status, TgsVector gravityStepDt, float invDt)
{
    const PxU64 total = PxU64(p.start)+p.bodies;
    // A conflicting status/velocity binding would let the preflight clear live
    // solver state. Reject aliases before recording any transfer or dispatch.
    const Buffer* all[] = {&velocities,&refs,&active,&bodies,&status};
    for(PxU32 i=0;i<5;++i)
    {
        if(!all[i]->handle || !all[i]->size || all[i]->size>ctx.properties.limits.maxStorageBufferRange)
        {
            PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Invalid TGS storage buffer %u",i);
            return false;
        }
        for(PxU32 j=0;j<i;++j)
            if(all[i]->handle==all[j]->handle)
            {
                PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"TGS storage buffers %u and %u alias",i,j);
                return false;
            }
    }
    if(!p.start || !p.slabs || p.averageBase%96 || p.averageBase>p.outputBase ||
       p.outputBase+3*total>velocities.size/16 || total>bodies.size/sizeof(TgsBodyData) ||
       statusBytes(p)>status.size || !PxIsFinite(gravityStepDt.x) || !PxIsFinite(gravityStepDt.y) ||
       !PxIsFinite(gravityStepDt.z) || !PxIsFinite(gravityStepDt.w) || !PxIsFinite(invDt) ||
       gravityStepDt.w<=0 || invDt<=0)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Invalid TGS body layout or time step");
        return false;
    }
    if(!average.prepare(velocities,refs,active,p,&status)) return false;
    params = {PxU32(total),p.start,p.slabs,p.outputBase,p.averageBase,0,0,invDt,gravityStepDt};
    const Buffer* buffers[] = {&velocities,&refs,&bodies,&status};
    updateBindings(buffers,4);
    vkCmdFillBuffer(cmd,status.handle,0,statusBytes(p),0);
    dependency(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
    dispatch(Validate);
    dispatch(Initialize);
    dispatch(Scatter);
    return true;
}

void TgsBodies::dispatch(Stage stage)
{
    // Separate scatter from integration so inertia and rotation are evaluated
    // once per body, even when there are many more slabs than subgroup lanes.
    const PxU32 slots = (params.total-params.start)*params.slabs;
    PxU32 count = params.total;
    if(stage==Validate || stage==Scatter) count = slots;
    if(stage==Accelerate) count += slots;
    if(!count) return;
    const PxU32 groups = (count+127)/128;
    const PxU32 rows = (groups+65534)/65535;
    const PxU32 width = (groups+rows-1)/rows;
    params.op = stage;
    params.rowSize = width*128;
    bind();
    vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(cmd,width,rows,1);
    dependency(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);
}

void TgsBodies::reduce()
{
    average.record(cmd);
    dependency(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);
}

void TgsBodies::propagate(bool velocityIteration)
{
    if(!velocityIteration) dispatch(Integrate);
    dispatch(Scatter);
}
} }
