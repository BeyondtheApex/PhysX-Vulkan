// SPDX-License-Identifier: Apache-2.0
#include "ParticleDensity.h"
#include "ParticleConstraints.h"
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

bool ParticleDensity::validate(const ParticleGrid& g,const ParticleFluid& f,const Buffer& ordered,
    const Buffer& metadata,const ParticlePredict::Neighborhood& neighborhood,
    const Buffer& result,const Buffer* upstream) const
{
    const PxU64 n=g.capacity,groups=g.groups,limit=ctx.properties.limits.maxStorageBufferRange;
    const PxU64 slots=n*neighborhood.limit;
    const PxU64 materials=PxU64(g.materials)*g.materialStride;
    if(!n || !groups || !g.materials || !neighborhood.limit || (g.flags&ParticleGrid::eDIFFUSE) ||
       g.materialStride<10 || materials>limit/4 || slots>limit/12 ||
       ordered.size<4*17*n || metadata.size<4*(1+n+groups+materials) || (upstream && upstream->size<4) ||
       neighborhood.result.size<4*(3*slots+n) || result.size<4*(4+8*groups+15*n)) return false;
    const Buffer* streams[]={&ordered,&metadata,&neighborhood.result,&result,upstream};
    for(PxU32 i=0;i<(upstream?5u:4u);++i)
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
    return true;
}

bool ParticleDensity::record(VkCommandBuffer target,const ParticleGrid& g,const ParticleFluid& f,
    const Buffer& ordered,const Buffer& metadata,const Buffer& upstream,
    const ParticlePredict::Neighborhood& neighborhood,const Buffer& result)
{
    if(!prepareDensity(target,g,f,ordered,metadata,upstream,neighborhood,result)) return false;
    dispatchDensity(target,g,f,neighborhood.limit);
    return true;
}

bool ParticleDensity::prepareDensity(VkCommandBuffer target,const ParticleGrid& g,const ParticleFluid& f,
    const Buffer& ordered,const Buffer& metadata,const Buffer& upstream,
    const ParticlePredict::Neighborhood& neighborhood,const Buffer& result)
{
    if(!target || !validate(g,f,ordered,metadata,neighborhood,result,&upstream) || !init()) return false;
    const Buffer* streams[]={&ordered,&metadata,&neighborhood.result,&result};
    updateBindings(streams,4);
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
    const VkBufferCopy status={0,4,4};
    vkCmdCopyBuffer(target,upstream.handle,result.handle,1,&status);
    return true;
}

void ParticleDensity::dispatchDensity(VkCommandBuffer target,const ParticleGrid& g,const ParticleFluid& f,PxU32 limit)
{
    bind(target);
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    Push p={g.capacity,g.groups,g.materials,g.materialStride,limit,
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
}

bool ParticleDensity::solve(VkCommandBuffer target,const ParticleGrid& g,const ParticleFluid& f,
    const ParticleIteration& it,const Buffer& ordered,const Buffer& metadata,const Buffer& upstream,
    const ParticlePredict::Neighborhood& neighborhood,const Buffer& result,const Buffer& state,const ParticleMotion* motion,
    bool deferIntegration,ParticleConstraints* constraints)
{
    struct SolvePush
    {
        PxU32 n,groups,materials,stride,limit,row,stage;
        float radius,invRadius,solid,invDensity,spiky1,spiky2,dt,coefficient,relaxation,invDt;
        PxU32 skipPosition;
    };
    static_assert(sizeof(SolvePush)==72,"Particle solver push layout");
    const PxU64 n=g.capacity,slots=n*neighborhood.limit;
    if(!target || !validate(g,f,ordered,metadata,neighborhood,result,&state) ||
       g.materialStride<15 || state.size<64*n || result.size<4*(4+4*PxU64(g.groups)+16*n+2*slots)) return false;
    const float solid=2.f*neighborhood.solidRestOffset;
    if(!std::isfinite(solid) || solid<=0 || !std::isfinite(it.dt) || it.dt<=0 ||
       !std::isfinite(it.coefficient) || !std::isfinite(it.relaxation) || it.relaxation<=0) return false;
    if(!std::isfinite(1.f/it.dt) || state.handle==upstream.handle ||
       (state.memory && state.memory==upstream.memory)) return false;
    static const PxU32 code[]={
#include "ParticleSolve.inl"
    };
    if(!solver.pipeline && !solver.create(code,sizeof(code),sizeof(SolvePush),4,alternate,2)) return false;
    const PxU32 corrections=4+4*g.groups+12*g.capacity;
    if(motion && (!it.updates || motion->dt!=it.dt || motion->positionIterations>it.updates ||
       ((g.flags&ParticleGrid::eTGS)!=0)!=(motion->positionIterations!=0) ||
       !frame.prepare(target,g,*motion,ordered,metadata,state,result,corrections))) return false;
    if(!prepareDensity(target,g,f,ordered,metadata,upstream,neighborhood,result)) return false;
    const Buffer* streams[]={&ordered,&metadata,&neighborhood.result,&result};
    solver.updateBindings(streams,4);
    streams[0]=&state;
    solver.updateBindings(streams,4,alternate[0]);
    streams[0]=&ordered;
    streams[2]=&state;
    solver.updateBindings(streams,4,alternate[1]);
    const PxU32 blocks=(g.capacity+127)/128,rows=(blocks+65534)/65535,width=(blocks+rows-1)/rows;
    SolvePush p={g.capacity,g.groups,g.materials,g.materialStride,neighborhood.limit,width*128,0,
        f.radius,1.f/f.radius,solid,1.f/f.restDensity,f.spiky1,f.spiky2,it.dt,it.coefficient,it.relaxation,1.f/it.dt,PxU32(it.skipPosition)};
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    // TGS steps precede density, which normally imports prediction errors.
    // Latch the upstream status before any access to the unpublished grid.
    if(motion && motion->positionIterations)
    {
        p.stage=5;
        solver.bind(target);
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        vkCmdPushConstants(target,solver.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,1,1,1);
    }
    ParticleFluid next=f;
    next.potentials=false;
    const PxU32 count=PxMax(1u,it.updates);
    for(PxU32 i=0;i<count;++i)
    {
        if(motion && i<motion->positionIterations && !frame.step(i==0)) return false;
        dispatchDensity(target,g,i?next:f,neighborhood.limit);
        for(p.stage=f.disabled?3u:0u;p.stage<(it.updates?5u:3u);++p.stage)
        {
            if(p.stage==0) solver.bind(target);
            if(p.stage==1) solver.bind(target,alternate[0]);
            if(p.stage==3)
            {
                if(constraints) constraints->iterate(target,motion && i>=motion->positionIterations,true);
                solver.bind(target,alternate[1]);
            }
            vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0,1,&b,0,nullptr,0,nullptr);
            vkCmdPushConstants(target,solver.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
            vkCmdDispatch(target,width,rows,1);
        }
    }
    if(motion)
    {
        if((g.flags&ParticleGrid::eTGS) && !frame.finalizeVelocity()) return false;
        if(!deferIntegration) return finishMotion(target,g,f,ordered,metadata,neighborhood,result);
    }
    return true;
}

bool ParticleDensity::finishMotion(VkCommandBuffer target,const ParticleGrid& g,const ParticleFluid& f,
    const Buffer& ordered,const Buffer& metadata,const ParticlePredict::Neighborhood& neighborhood,const Buffer& result)
{
    return velocity(target,g,f,ordered,metadata,neighborhood,result) && frame.integrate();
}

bool ParticleDensity::velocity(VkCommandBuffer target,const ParticleGrid& g,const ParticleFluid& f,
    const Buffer& ordered,const Buffer& metadata,const ParticlePredict::Neighborhood& neighborhood,
    const Buffer& result)
{
    struct VelocityPush
    {
        PxU32 capacity,groups,materials,stride,limit,row,stage,tmp;
        float radius,invRadius,spiky2,scale;
    };
    static_assert(sizeof(VelocityPush)==48,"Particle vorticity push layout");
    const PxU64 tmp=4+4*PxU64(g.groups)+8*PxU64(g.capacity);
    if(!target || !validate(g,f,ordered,metadata,neighborhood,result,nullptr) ||
       result.size<4*(tmp+8*PxU64(g.capacity)) ||
       !std::isfinite(g.dt) || g.dt<=0 || !std::isfinite(g.dt*(1.f/f.restDensity))) return false;
    static const PxU32 code[]={
#include "ParticleVorticity.inl"
    };
    if(!spin.pipeline && !spin.create(code,sizeof(code),sizeof(VelocityPush),4)) return false;
    const Buffer* streams[]={&ordered,&metadata,&neighborhood.result,&result};
    spin.updateBindings(streams,4);
    const PxU32 blocks=(g.capacity+127)/128,rows=(blocks+65534)/65535,width=(blocks+rows-1)/rows;
    VelocityPush p={g.capacity,g.groups,g.materials,g.materialStride,neighborhood.limit,width*128,0,
                    PxU32(tmp),f.radius,1.f/f.radius,f.spiky2,g.dt*(1.f/f.restDensity)};
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    spin.bind(target);
    for(;p.stage<2;++p.stage)
    {
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        vkCmdPushConstants(target,spin.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,width,rows,1);
    }
    return true;
}
} }
