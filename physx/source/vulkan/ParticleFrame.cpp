// SPDX-License-Identifier: Apache-2.0
#include "ParticleFrame.h"
#include <cmath>

namespace physx { namespace vk {

bool ParticleFrame::init()
{
    static const PxU32 code[]={
#include "ParticleFrame.inl"
    };
    return pipeline || create(code,sizeof(code),sizeof(params),4);
}

bool ParticleFrame::prepare(VkCommandBuffer commands,const ParticleGrid& g,const ParticleMotion& m,
    const Buffer& ordered,const Buffer& metadata,const Buffer& state,const Buffer& work,PxU32 corrections)
{
    target=VK_NULL_HANDLE;
    const PxU64 n=g.capacity,limit=ctx.properties.limits.maxStorageBufferRange;
    const PxU64 words=PxU64(g.materials)*g.materialStride;
    if(!commands || !n || !g.groups || !g.materials || g.materialStride<4 ||
       (g.flags&ParticleGrid::eDIFFUSE) || (m.locks&~7u) || words>limit/4 ||
       ordered.size<80*n || metadata.size<4*(1+n+g.groups+words) ||
       state.size<32*n || corrections<4 || work.size<4*(corrections+4*n)) return false;
    const Buffer* streams[]={&ordered,&metadata,&state,&work};
    for(PxU32 i=0;i<4;++i)
    {
        if(!streams[i]->handle || streams[i]->size>limit) return false;
        for(PxU32 j=0;j<i;++j)
            if(streams[i]->handle==streams[j]->handle ||
               (streams[i]->memory && streams[i]->memory==streams[j]->memory)) return false;
    }
    const float values[]={m.dt,m.maxVelocity,m.velocityScale,m.epsilon,g.dt,g.gx,g.gy,g.gz};
    for(float v:values) if(!std::isfinite(v)) return false;
    if(m.dt<=0 || m.maxVelocity<0 || m.epsilon<0 || g.dt<=0 || !std::isfinite(1.f/g.dt)) return false;
    if(!init()) return false;
    updateBindings(streams,4);
    params={g.capacity,g.groups,g.materials,g.materialStride,g.flags&ParticleGrid::eFORCES_EACH_ITERATION,
            0,0,m.locks,m.dt,1.f/g.dt,m.velocityScale,m.maxVelocity,g.gx,g.gy,g.gz,m.epsilon,corrections};
    target=commands;
    return true;
}

void ParticleFrame::pair(PxU32 stage)
{
    bind(target);
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    const PxU32 blocks=(params.capacity+127)/128,rows=(blocks+65534)/65535,width=(blocks+rows-1)/rows;
    params.row=width*128;
    for(params.stage=stage;params.stage<stage+2;++params.stage)
    {
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(target,width,rows,1);
    }
}

bool ParticleFrame::step(bool first)
{
    if(!target) return false;
    params.flags=(params.flags&~1u)|PxU32(first);
    pair(0);
    return true;
}

bool ParticleFrame::finalizeVelocity()
{
    if(!target) return false;
    if(!(params.flags&ParticleGrid::eFORCES_EACH_ITERATION)) pair(2);
    return true;
}

bool ParticleFrame::integrate()
{
    if(!target) return false;
    pair(4);
    return true;
}
} }
