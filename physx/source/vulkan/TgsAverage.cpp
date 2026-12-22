// SPDX-License-Identifier: Apache-2.0
#include "TgsAverage.h"

namespace physx { namespace vk {
bool TgsAverage::init()
{
    static_assert(sizeof(Push)==36, "TGS shader parameter layout");
    static const PxU32 code[] = {
#include "TgsAverage.inl"
    };
    return create(code,sizeof(code),sizeof(Push),4);
}

bool TgsAverage::prepare(const Buffer& velocities, const Buffer& refs, const Buffer& active, const AverageParams& p,
                         const Buffer* status)
{
    constants = {};
    if(!p.bodies) return true;
    PxU32 lanes = 1;
    while(lanes < p.slabs && lanes < 32) lanes *= 2;
    const PxU64 slots = PxU64(p.bodies)*p.slabs;
    const PxU64 total = PxU64(p.start)+p.bodies;
    if(!p.slabs || p.lanes!=lanes || (status && status->size<4) ||
       slots>refs.size/4 || (total+p.articulations)*((PxU64(p.slabs)+31)/32)>active.size/4 ||
       p.averageBase+96*((slots+31)/32)>p.outputBase || p.outputBase+2*total>velocities.size/16)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Invalid TGS velocity averaging layout or dispatch size");
        return false;
    }
    const Buffer* buffers[] = {&velocities,&refs,&active,status ? status : &refs};
    updateBindings(buffers,4);
    constants = {p,0,status ? 1u : 0u};
    return true;
}

void TgsAverage::record(VkCommandBuffer target)
{
    const AverageParams& params = constants.p;
    if(!params.bodies) return;
    const PxU32 groups = (params.bodies*params.lanes+127)/128;
    const PxU32 rows = (groups+65534)/65535;
    const PxU32 width = (groups+rows-1)/rows;
    constants.rowSize = width*128;
    bind(target);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(constants),&constants);
    vkCmdDispatch(target,width,rows,1);
}
} }
