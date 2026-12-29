// SPDX-License-Identifier: Apache-2.0
#include "ParticleDensity.h"
#include "ParticleSimulation.h"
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
    if(!target || !validate(g,f,ordered,metadata,neighborhood,result,&upstream)) return false;
    const bool local=useLocalDensity(g.capacity,neighborhood.limit);
    if(local)
    {
        static const PxU32 code[]={
#include "ParticleDensityLocal.inl"
        };
        if(!localDensity.pipeline && !localDensity.create(code,sizeof(code),sizeof(Push),4)) return false;
    }
    else if(!init()) return false;
    const Buffer* streams[]={&ordered,&metadata,&neighborhood.result,&result};
    ComputePass& pass=local?localDensity:*this;
    pass.updateBindings(streams,4);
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

void ParticleDensity::dispatchDensity(VkCommandBuffer target,const ParticleGrid& g,const ParticleFluid& f,PxU32 limit,bool classify,bool transient)
{
    const bool local=useLocalDensity(g.capacity,limit);
    ComputePass& pass=local?localDensity:*this;
    pass.bind(target);
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    Push p={g.capacity,g.groups,g.materials,g.materialStride,limit,
            PxU32(f.potentials)|(PxU32(f.disabled)<<1)|(PxU32(classify)<<2)|(PxU32(transient)<<3),0,0,f.radius,1.f/f.radius,f.restOffset,f.restDensity,
            1.f/f.restDensity,f.surfaceScale,f.spiky1,f.spiky2,f.lambdaScale,f.boundary};
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    for(;p.stage<3;++p.stage)
    {
        const PxU32 count=p.stage==0 || (transient && p.stage==2) ? g.groups :
                          p.stage==1 ? g.capacity : PxMax(g.capacity,g.groups);
        // Stage 1 assigns one whole workgroup to each sorted column.
        const PxU32 lanes=local?32u:128u;
        const PxU32 blocks=local && p.stage==1 ? count : (count+lanes-1)/lanes;
        const PxU32 rows=(blocks+65534)/65535,width=(blocks+rows-1)/rows;
        p.row=width*lanes;
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        vkCmdPushConstants(target,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,width,rows,1);
    }
}

bool ParticleDensity::solve(VkCommandBuffer target,const ParticleGrid& g,const ParticleFluid& f,
    const ParticleIteration& it,const Buffer& ordered,const Buffer& metadata,const Buffer& upstream,
    const ParticlePredict::Neighborhood& neighborhood,const Buffer& result,const Buffer& state,const ParticleMotion* motion,
    bool deferIntegration,ParticleConstraints* constraints)
{
    if(!beginIterations(target,g,f,it,ordered,metadata,upstream,neighborhood,result,state,motion)) return false;
    for(PxU32 i=0;i<PxMax(1u,it.updates);++i)
        if(!iterate(target,g,f,it,motion,i,constraints)) return false;
    if(!endIterations(g,motion)) return false;
    return !motion || deferIntegration || finishMotion(target,g,f,ordered,metadata,neighborhood,result);
}

bool ParticleDensity::beginIterations(VkCommandBuffer target,const ParticleGrid& g,const ParticleFluid& f,
    const ParticleIteration& it,const Buffer& ordered,const Buffer& metadata,const Buffer& upstream,
    const ParticlePredict::Neighborhood& neighborhood,const Buffer& result,const Buffer& state,const ParticleMotion* motion)
{
    static_assert(sizeof(SolvePush)==76,"Particle solver push layout");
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
    static const PxU32 wideCode[]={
#include "ParticleSolveVector.inl"
    };
    // Vector access requires the private ordered grid, not private
    // correction ownership. ParticleOrder initializes phase[N] and the
    // adjacent indices, including inactive tails. The flat alternate has
    // 16*N words. Short or external neighborhood views stay scalar.
    // Keep this pass across PGS/TGS, callbacks and capacity changes.
    const bool wide=motion && neighborhood.implicitFluidForces && ordered.size>=80*n;
    auto& solver=wide ? vectorSolve : scalarSolve;
    auto& alternate=solver.alternate;
    if(!solver.pipeline && !solver.create(wide ? wideCode : code,wide ? sizeof(wideCode) : sizeof(code),
                                         sizeof(SolvePush),4,alternate,2)) return false;
    wideState=wide;
    const bool local=!f.disabled && useLocalProjection(g.capacity,neighborhood.limit,neighborhood.implicitFluidForces);
    if(local && !localProjection.pipeline)
    {
        static const PxU32 localCode[]={
#include "ParticleProjectionLocal.inl"
        };
        if(!localProjection.create(localCode,sizeof(localCode),sizeof(SolvePush),4)) return false;
    }
    const PxU32 corrections=4+4*g.groups+12*g.capacity;
    if(motion && (!it.updates || motion->dt!=it.dt || it.positions>it.updates || motion->positionIterations>it.updates ||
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
    SolvePush& p=solveParams;
    p={g.capacity,g.groups,g.materials,g.materialStride,neighborhood.limit,width*128,0,
        f.radius,1.f/f.radius,solid,1.f/f.restDensity,f.spiky1,f.spiky2,it.dt,it.coefficient,it.relaxation,1.f/it.dt,
        PxU32(it.skipPosition),PxU32(neighborhood.implicitFluidForces)};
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
    return true;
}

bool ParticleDensity::iterate(VkCommandBuffer target,const ParticleGrid& g,const ParticleFluid& f,
    const ParticleIteration& it,const ParticleMotion* motion,PxU32 i,ParticleConstraints* constraints,bool defer,bool transient)
{
    auto& solver=wideState ? vectorSolve : scalarSolve;
    auto& alternate=solver.alternate;
    SolvePush& p=solveParams;
    const PxU32 width=p.row/128,rows=(g.capacity+p.row-1)/p.row;
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    ParticleFluid next=f;
    next.potentials=false;
    if(motion && i<motion->positionIterations && !frame.step(i==0)) return false;
    dispatchDensity(target,g,i?next:f,p.limit,p.implicitFluidForces!=0,transient);
    // The independent private PGS solve has no external producer of
    // particle deltas. Predict cleared them and this path never touches
    // the flat accumulator. Each iteration owns a fresh, sorted scratch row.
    const bool direct=transient && !defer && !f.disabled && !f.potentials &&
                      it.updates && p.implicitFluidForces && !(g.flags&ParticleGrid::eTGS);
    const bool local=useLocalProjection(g.capacity,p.limit,p.implicitFluidForces!=0);
    for(p.stage=f.disabled?3u:0u;p.stage<(it.updates?5u:3u);++p.stage)
    {
        // Private accumulator publication is folded into stage 6. The
        // following constraint or update still starts with a full barrier.
        if(transient && p.stage==2) continue;
        const bool tiled=local && p.stage==0;
        ComputePass& pass=tiled?localProjection:solver;
        // The tiled projection shares the solver set. Switch back for
        // stage 11 even when private PGS skips the flat accumulator.
        if(p.stage==0) pass.bind(target,solver.set);
        if(p.stage==1)
        {
            if(!direct) solver.bind(target,alternate[0]);
            else if(local) solver.bind(target);
        }
        if(p.stage==3)
        {
            if(constraints)
                constraints->iterateBank(target,motion && i>=motion->positionIterations,true,
                                         i+1==it.positions,direct);
            if(defer) return true;
            solver.bind(target,alternate[1]);
        }
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        SolvePush launch=p;
        if(transient && p.stage!=0) launch.stage=p.stage==1?6u:p.stage+4u;
        if(direct)
        {
            if(p.stage==0) launch.stage=9;  // project into private correction rows
            if(p.stage==1) launch.stage=11; // latch errors only
            if(p.stage==3) launch.stage=10; // consume private correction rows
        }
        vkCmdPushConstants(target,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(launch),&launch);
        if(tiled) vkCmdDispatch(target,g.capacity,1,1);
        else if(launch.stage==8 || launch.stage==11) vkCmdDispatch(target,1,1,1);
        else vkCmdDispatch(target,width,rows,1);
    }
    return true;
}

// Mixed FEM solvers add to the sorted correction bank after the
// particle and rigid projections. Consume and clear it only once.
void ParticleDensity::apply(VkCommandBuffer target,const ParticleGrid& g)
{
    auto& solver=wideState ? vectorSolve : scalarSolve;
    auto& alternate=solver.alternate;
    SolvePush& p=solveParams;
    solver.bind(target,alternate[1]);
    for(p.stage=3;p.stage<5;++p.stage)
    {
        particleEventBarrier(target);
        vkCmdPushConstants(target,solver.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,p.row/128,(g.capacity+p.row-1)/p.row,1);
    }
}

bool ParticleDensity::endIterations(const ParticleGrid& g,const ParticleMotion* motion)
{
    return !motion || !(g.flags&ParticleGrid::eTGS) || frame.finalizeVelocity();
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
