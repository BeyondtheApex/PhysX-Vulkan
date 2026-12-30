// SPDX-License-Identifier: Apache-2.0
#include "ParticlePredict.h"
#include <cmath>

namespace physx { namespace vk {

struct OrderPush { PxU32 n,hash,cells,tiles,width,stage,pass,diffuse,splitScan; };
struct NeighborPush { PxU32 n,width,x,y,z,limit,rest; float cell,solid; PxU32 implicitFluidForces; };
struct ParticlePush { ParticleGrid grid; PxU32 row,stage,rest; };
static_assert(sizeof(ParticlePush)==64 && sizeof(NeighborPush)==40,"Particle push layout");

bool ParticlePredict::init()
{
    static const PxU32 code[]={
#include "ParticlePredict.inl"
    };
    return pipeline || create(code,sizeof(code),sizeof(ParticlePush),3);
}

bool ParticlePredict::record(VkCommandBuffer target,const ParticleGrid& g,const Buffer& state,
                             const Buffer& metadata,const Buffer& work,const Buffer* ordered,
                             const Neighborhood* neighborhood)
{
    return project(target,g,state,metadata,work,ordered,neighborhood,false);
}

bool ParticlePredict::project(VkCommandBuffer target,const ParticleGrid& g,const Buffer& state,
                              const Buffer& metadata,const Buffer& work,const Buffer* ordered,
                              const Neighborhood* neighborhood,bool deferOrder)
{
    using G=ParticleGrid;
    const PxU64 n=g.capacity;
    const bool diffuse=(g.flags&G::eDIFFUSE)!=0;
    const PxU64 limit=ctx.properties.limits.maxStorageBufferRange;
    const bool skipNeighbors=(g.flags&G::eDISABLE_NEIGHBORS)!=0;
    if(!target || !n || (g.flags&~31u) || (diffuse && skipNeighbors) ||
       (!diffuse && (g.flags&G::eDIFFUSE_CONTACTS)) ||
       !std::isfinite(g.dt) || g.dt<=0 || !std::isfinite(g.cell) || g.cell<=0 ||
       !std::isfinite(g.gx) || !std::isfinite(g.gy) || !std::isfinite(g.gz) ||
       !g.x || !g.y || !g.z ||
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
    if(ordered)
    {
        const PxU64 cells=PxU64(g.x)*g.y*g.z;
        if(!ordered->handle || ordered->size>limit || ordered->size<4*(20*n+2*cells)) return false;
        for(const auto* other:streams)
            if(ordered->handle==other->handle || (other->memory && other->memory==ordered->memory)) return false;
        static const PxU32 code[]={
#include "ParticleOrder.inl"
        };
        if(!order.pipeline && !order.create(code,sizeof(code),sizeof(OrderPush),4)) return false;
    }
    PxU32 rest=0;
    if(neighborhood)
    {
        const Neighborhood& job=*neighborhood;
        if(!ordered || diffuse || !job.limit || !job.result.handle || !std::isfinite(job.solidRestOffset) ||
           job.solidRestOffset<0 || job.result.size>limit || n*job.limit>limit/12 ||
           job.result.size<4*n*(1+3ull*job.limit)) return false;
        const Buffer* all[]={&state,&metadata,&work,ordered};
        for(auto* other:all)
            if(job.result.handle==other->handle || (other->memory && other->memory==job.result.memory)) return false;
        const PxU64 base=1+n+g.groups+PxU64(g.materialStride)*g.materials;
        if(job.rest && metadata.size<4*(base+4*n)) return false;
        rest=job.rest?PxU32(base):PX_MAX_U32;
        static const PxU32 code[]={
#include "ParticleNeighbors.inl"
        };
        static const PxU32 tileCode[]={
#include "ParticleNeighborsTile.inl"
        };
        if(!skipNeighbors)
        {
            const bool tile=useTiledNeighbors(g.capacity,job.limit);
            ComputePass& search=tile?tiledNeighbors:neighbors;
            if(!search.pipeline && !search.create(tile?tileCode:code,tile?sizeof(tileCode):sizeof(code),
                                                   sizeof(NeighborPush),4)) return false;
        }
    }
    if(!init()) return false;
    const PxU32 blocks=(g.capacity+127)/128,rows=(blocks+65534)/65535,width=(blocks+rows-1)/rows;
    ParticlePush p={g,width*128,0,rest};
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
    if(ordered && !deferOrder) recordOrder(target,g,state,metadata,work,*ordered,neighborhood);
    return true;
}

void ParticlePredict::recordOrder(VkCommandBuffer target,const ParticleGrid& g,const Buffer& state,
                                  const Buffer& metadata,const Buffer& work,const Buffer& ordered,
                                  const Neighborhood* neighborhood)
{
    const PxU64 n=g.capacity;
    const bool diffuse=(g.flags&ParticleGrid::eDIFFUSE)!=0;
    const bool skipNeighbors=(g.flags&ParticleGrid::eDISABLE_NEIGHBORS)!=0;
    const PxU32 blocks=(g.capacity+127)/128,rows=(blocks+65534)/65535,width=(blocks+rows-1)/rows;
    const PxU32 rest=neighborhood && neighborhood->rest?
        PxU32(1+n+g.groups+PxU64(g.materialStride)*g.materials):PX_MAX_U32;
    if(neighborhood && skipNeighbors)
    {
        // Vorticity and public callbacks consume counts even when the
        // solver is off. Do not reuse an earlier frame's sorted indices.
        vkCmdFillBuffer(target,neighborhood->result.handle,12*n*neighborhood->limit,4*n,0);
        neighborhood=nullptr;
    }
    const Buffer* all[]={&state,&metadata,&work,&ordered};
    order.updateBindings(all,4);
    order.bind(target);
    const PxU32 diffuseFlag=diffuse?1u:0u;
    OrderPush q={g.capacity,4+(diffuse?1u:25u)*g.capacity,g.x*g.y*g.z,blocks,0,0,0,diffuseFlag,
                 PxU32(blocks>=128)};
    auto dispatch=[&](PxU32 stage,PxU32 groups)
    {
        const PxU32 height=(groups+65534)/65535;
        q.width=(groups+height-1)/height;
        q.stage=stage;
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        vkCmdPushConstants(target,order.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(q),&q);
        vkCmdDispatch(target,q.width,height,1);
    };
    // Sorting only needs the significant digits of the cell index. An
    // even pass count leaves the result in the final key/rank region.
    // Empty diffuse entries have the largest digit and follow live
    // entries on ties because every scatter preserves input order.
    PxU32 passes=2;
    while(passes<8 && ((q.cells-1)>>(4*passes))) passes+=2;
    for(;q.pass<passes;++q.pass)
    {
        dispatch(0,blocks);
        // One workgroup per digit for large tables. Its totals follow
        // 16*blocks counters in the dead [2*n,18*n) sort scratch range.
        dispatch(1,q.splitScan ? 16u : 1u);
        dispatch(2,blocks);
    }
    dispatch(3,PxMax(blocks,(q.cells+127)/128));
    dispatch(4,blocks);
    if(neighborhood)
    {
        const auto& job=*neighborhood;
        const Buffer* inputs[]={&ordered,&metadata,&work,&job.result};
        const bool tile=useTiledNeighbors(g.capacity,job.limit);
        ComputePass& search=tile?tiledNeighbors:neighbors;
        search.updateBindings(inputs,4);
        search.bind(target);
        const NeighborPush args={g.capacity,width*128,g.x,g.y,g.z,job.limit,rest,g.cell,job.solidRestOffset,PxU32(job.implicitFluidForces)};
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        vkCmdPushConstants(target,search.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(args),&args);
        vkCmdDispatch(target,tile?g.capacity:width,rows,1);
    }
}
} }
