// SPDX-License-Identifier: Apache-2.0
#include "ParticleDensity.h"
#include <cmath>

namespace physx { namespace vk {

namespace {
    struct Push
    {
        PxU32 capacity,groups,materials,stride,limit,flags,row,stage;
        float radius,invRadius,restOffset,restDensity,invRestDensity,surfaceScale,spiky1,spiky2,lambdaScale,boundary;
    };
    static_assert(sizeof(Push)==72,"Particle density push layout");
}

bool ParticleDensity::init()
{
    static const PxU32 code[]={
#include "ParticleDensity.inl"
    };
    return pipeline || create(code,sizeof(code),sizeof(Push),4);
}

bool ParticleDensity::record(VkCommandBuffer target,const ParticleGrid& g,const ParticleFluid& f,
    const Buffer& ordered,const Buffer& metadata,const Buffer& upstream,
    const ParticlePredict::Neighborhood& neighborhood,const Buffer& result)
{
    const PxU64 n=g.capacity,groups=g.groups,limit=ctx.properties.limits.maxStorageBufferRange;
    const PxU64 slots=n*neighborhood.limit;
    const PxU64 materials=PxU64(g.materials)*g.materialStride;
    if(!target || !n || !groups || !g.materials || !neighborhood.limit || (g.flags&ParticleGrid::eDIFFUSE) ||
       g.materialStride<10 || materials>limit/4 || slots>limit/12 ||
       ordered.size<4*17*n || metadata.size<4*(1+n+groups+materials) || upstream.size<4 ||
       neighborhood.result.size<4*(3*slots+n) || result.size<4*(4+8*groups+15*n)) return false;
    const Buffer* streams[]={&ordered,&metadata,&neighborhood.result,&result,&upstream};
    for(PxU32 i=0;i<5;++i)
    {
        if(!streams[i]->handle || streams[i]->size>limit) return false;
        for(PxU32 j=0;j<i;++j)
            if(streams[i]->handle==streams[j]->handle ||
               (streams[i]->memory && streams[i]->memory==streams[j]->memory)) return false;
    }
    const float positive[]={f.radius,f.restOffset,f.restDensity,f.surfaceScale,f.spiky1,f.spiky2,f.lambdaScale};
    for(float v:positive) if(!std::isfinite(v) || v<=0) return false;
    if(!std::isfinite(f.boundary) || f.boundary<0 || f.radius>g.cell || !std::isfinite(g.cell) ||
       !std::isfinite(1.f/f.radius) || !std::isfinite(1.f/f.restDensity)) return false;
    if(!init()) return false;
    updateBindings(streams,4);
    bind(target);
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
    const VkBufferCopy status={0,4,4};
    vkCmdCopyBuffer(target,upstream.handle,result.handle,1,&status);
    Push p={g.capacity,g.groups,g.materials,g.materialStride,neighborhood.limit,
            PxU32(f.potentials)|(PxU32(f.disabled)<<1),0,0,f.radius,1.f/f.radius,f.restOffset,f.restDensity,
            1.f/f.restDensity,f.surfaceScale,f.spiky1,f.spiky2,f.lambdaScale,f.boundary};
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    for(;p.stage<3;++p.stage)
    {
        const PxU32 count=p.stage==0?g.groups:p.stage==1?g.capacity:PxMax(g.capacity,g.groups);
        const PxU32 blocks=(count+127)/128,rows=(blocks+65534)/65535,width=(blocks+rows-1)/rows;
        p.row=width*128;
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,width,rows,1);
    }
    return true;
}
} }
