// SPDX-License-Identifier: Apache-2.0
#include "ParticlePredict.h"
#include <cmath>

namespace physx { namespace vk {

struct ParticlePush { ParticleGrid grid; PxU32 row,stage; };
static_assert(sizeof(ParticlePush)==60,"Particle push layout");

bool ParticlePredict::init()
{
    static const PxU32 code[]={
#include "ParticlePredict.inl"
    };
    return pipeline || create(code,sizeof(code),sizeof(ParticlePush),3);
}

bool ParticlePredict::record(VkCommandBuffer target,const ParticleGrid& g,const Buffer& state,
                             const Buffer& metadata,const Buffer& work)
{
    using G=ParticleGrid;
    const PxU64 n=g.capacity;
    const bool diffuse=(g.flags&G::eDIFFUSE)!=0;
    const PxU64 limit=ctx.properties.limits.maxStorageBufferRange;
    if(!target || !n || (g.flags&~15u) || (!diffuse && (g.flags&G::eDIFFUSE_CONTACTS)) ||
       !std::isfinite(g.dt) || g.dt<=0 || !std::isfinite(g.cell) || g.cell<=0 ||
       !std::isfinite(g.gx) || !std::isfinite(g.gy) || !std::isfinite(g.gz) ||
       !g.x || !g.y || !g.z || (g.x&(g.x-1)) || (g.y&(g.y-1)) || (g.z&(g.z-1)) ||
       PxU64(g.x)*g.y>PX_MAX_U32/g.z ||
       (!diffuse && (!g.groups || !g.materials || g.materialStride<5 || PxU64(g.materialStride)*g.materials>limit/4)))
        return false;
    const Buffer* streams[]={&state,&metadata,&work};
    for(PxU32 i=0;i<3;++i)
    {
        if(!streams[i]->handle || streams[i]->size>limit) return false;
        for(PxU32 j=0;j<i;++j)
            if(streams[i]->handle==streams[j]->handle ||
               (streams[i]->memory && streams[i]->memory==streams[j]->memory)) return false;
    }
    if(state.size<16*n*(diffuse?3:4) || work.size<4*(4+n*(diffuse?3:27)) ||
       metadata.size<4*(1+(diffuse?0:n+g.groups+PxU64(g.materialStride)*g.materials))) return false;
    if(!init()) return false;
    const PxU32 blocks=(g.capacity+127)/128,rows=(blocks+65534)/65535,width=(blocks+rows-1)/rows;
    ParticlePush p={g,width*128,0};
    updateBindings(streams,3);
    bind(target);
    for(;p.stage<2;++p.stage)
    {
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,width,rows,1);
    }
    return true;
}
} }
