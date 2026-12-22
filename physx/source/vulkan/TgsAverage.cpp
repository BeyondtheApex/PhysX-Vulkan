// SPDX-License-Identifier: Apache-2.0
#include "TgsAverage.h"

namespace physx { namespace vk {
bool TgsAverage::init()
{
    static_assert(sizeof(AverageParams)==28, "TGS shader parameter layout");
    static const PxU32 code[] = {
#include "TgsAverage.inl"
    };
    return create(code,sizeof(code),sizeof(AverageParams),3);
}

bool TgsAverage::record(const Buffer& velocities, const Buffer& refs, const Buffer& active, const AverageParams& p)
{
    if(!p.bodies) return true;
    PxU32 lanes = 1;
    while(lanes < p.slabs && lanes < 32) lanes *= 2;
    const PxU64 slots = PxU64(p.bodies)*p.slabs;
    const PxU64 total = PxU64(p.start)+p.bodies;
    const PxU64 blocks = (PxU64(p.bodies)*lanes+127)/128;
    if(!p.slabs || p.lanes!=lanes || blocks>ctx.properties.limits.maxComputeWorkGroupCount[0] ||
       slots>refs.size/4 || (total+p.articulations)*((PxU64(p.slabs)+31)/32)>active.size/4 ||
       p.averageBase+96*((slots+31)/32)>p.outputBase || p.outputBase+2*total>velocities.size/16)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Invalid TGS velocity averaging layout or dispatch size");
        return false;
    }
    const Buffer* buffers[] = {&velocities,&refs,&active};
    updateBindings(buffers,3);
    bind();
    vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(cmd,PxU32(blocks),1,1);
    return true;
}
} }
