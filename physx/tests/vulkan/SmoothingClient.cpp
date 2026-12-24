// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <gpu/PxPhysicsGpu.h>
#include <PxParticleNeighborhoodProvider.h>
#include <PxSmoothing.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include <PxVulkanSmoothing.h>
#include "RegressionDevice.h"
#include "RegressionAllocation.h"
#endif
#include <cmath>
#include <cstdio>
#include <cstring>

using namespace physx;
namespace
{
#include "ParticleUtilityClient.h"

bool cloud(PxPhysics& physics,Context& ctx,Trace& trace)
{
    constexpr float offset=.125f;
    constexpr PxU32 limit=4096;
    constexpr PxU32 fluid=PxParticlePhaseFlag::eParticlePhaseFluid;
#ifdef TEST_CUDA
    auto* buffer=physics.createParticleBuffer(count+1,&ctx);
    PxScopedCudaLock lock(ctx);
    auto* gpu=PxGetPhysicsGpu();
    auto* grid=gpu->createParticleNeighborhoodProvider(&ctx,count,offset,limit);
    auto* generator=gpu->createSmoothedPositionGenerator(&ctx,count);
    auto* result=Ext::PxCudaHelpersExt::allocPinnedHostBuffer<PxVec4>(ctx,count);
#else
    auto* buffer=PxCreateVulkanParticleBuffer(physics,count+1,ctx);
    auto* grid=PxCreateVulkanParticleNeighborhoodProvider(ctx,count,offset,limit);
    auto* generator=PxCreateVulkanSmoothedPositionGenerator(ctx,count);
    Commands q{PxGetVulkanDevice(ctx)};
    RegressionAllocation external,active;
#endif
    auto run=[&]() {
        if(!buffer || !grid || !generator || grid->getCellSize()!=2.f*offset ||
           grid->getMaxGridCells()!=limit || grid->getMaxParticles()!=count ||
           generator->getMaxParticles()!=count || !generator->isEnabled()) return false;
#ifdef TEST_CUDA
        if(!result) return false;
        generator->setResultBufferHost(result);
#else
        if(!q.init() || !external.init(q.gpu,16*count,true) || !active.init(q.gpu,4*count,true) ||
           !generator->setResultBufferHost() || !generator->setMaxParticles(count+1) ||
           !generator->setMaxParticles(count) || generator->setMaxParticles(0) ||
           generator->setResultBufferDevice(external.buffer,count-1) ||
           generator->setResultBufferDevice(generator->getSmoothedPositionsDeviceBuffer(),count) ||
           !grid->setMaxParticles(count+1) || !grid->setMaxParticles(count) || grid->setCellProperties(0,.25f))
            return false;
        const auto views=buffer->getVulkanViews();
#endif
        Particles data={};
        for(PxU32 i=0;i<count;++i)
        {
            data.position[i]=PxVec4(.065f*float(int(i%16)-8),.0625f*float(int(i/16%16)-8),
                                   .05f*float(i/256),float(i%5));
            data.phase[i]=i%5?fluid:0;
            data.velocity[i]=PxVec4(PxZero);
        }
        // A pair half a radius apart, an exact duplicate and a particle
        // exactly one radius from the first. This also tests zero distance.
        data.position[0]=PxVec4(2,0,0,0);
        data.position[1]=PxVec4(2.125f,0,0,1);
        data.position[2]=PxVec4(2,0,0,2);
        data.position[3]=PxVec4(2.25f,0,0,3);
        if(!transfer(ctx,*buffer,data,true)) return false;
        constexpr PxU32 lengths[]={1,127,128,129,1003,count};
        for(PxU32 mode=0;mode<3;++mode)
        {
            const float strength=mode==0?.5f:(mode==1?1.f:0.f);
            generator->setSmoothing(strength);
            generator->setEnabled(mode!=1);
            if(generator->isEnabled()!=(mode!=1)) return false;
#ifndef TEST_CUDA
            if(mode==1 && (!generator->setResultBufferDevice(external.buffer,count) ||
               generator->getSmoothedPositionsHost() || generator->setMaxParticles(count+1))) return false;
            if(mode==2 && !generator->setResultBufferHost()) return false;
#endif
            for(PxU32 n:lengths)
            {
#ifdef TEST_CUDA
                grid->buildNeighborhood(buffer->getPositionInvMasses(),n,nullptr,mode==1?buffer->getPhases():nullptr);
                generator->generateSmoothedPositions(buffer->getPositionInvMasses(),*grid,n,offset,nullptr);
                if(ctx.getCudaContext()->streamSynchronize(nullptr)) return false;
#else
                if(!q.begin() || !grid->buildNeighborhood(views.positionInvMass,n,q.cmd,mode==1?views.phase:VK_NULL_HANDLE) ||
                   !generator->generateSmoothedPositions(views.positionInvMass,*grid,n,offset,q.cmd) ||
                   !q.finish(ctx) || grid->getStatus()) return false;
                const auto* result=mode==1?static_cast<const PxVec4*>(external.mapped):generator->getSmoothedPositionsHost();
#endif
                if(!trace.compare(result,n)) return false;
                for(PxU32 j=0;j<n;++j)
                {
                    if(result[j].w!=data.position[j].w) return false;
                    if((mode==2 || (mode==1 && !data.phase[j])) && result[j]!=data.position[j]) return false;
                }
                if(mode==0 && n>=4 && result[0].x!=2.015625f) return false;
            }
        }
#ifdef TEST_CUDA
        // CUDA documents cell = 2*offset. Probe a finer grid separately,
        // without treating the observed missing pair as a target value.
        grid->setCellProperties(limit,.0625f);
        generator->setSmoothing(.5f);
        grid->buildNeighborhood(buffer->getPositionInvMasses(),2,nullptr);
        generator->generateSmoothedPositions(buffer->getPositionInvMasses(),*grid,2,offset,nullptr);
        if(ctx.getCudaContext()->streamSynchronize(nullptr)) return false;
        std::printf("Smoothing fine grid diagnostic CUDA %.9g %.9g, geometric %.9g %.9g\n",
                    result[0].x,result[1].x,2.015625f,2.109375f);
#else
        // Deliberately overflow the grid. Require a reported failure,
        // then recover and check a non-contiguous active set and sentinels.
        auto* indices=static_cast<PxU32*>(active.mapped);
        indices[0]=3; indices[1]=1;
        auto* dst=static_cast<PxVec4*>(external.mapped);
        const PxVec4 guard(-9.f);
        for(PxU32 i=0;i<count;++i) dst[i]=guard;
        if(!generator->setResultBufferDevice(external.buffer,count) || !generator->setSmoothing(.5f)) return false;
        auto subset=[&](PxU32 cells,PxU32 expected) {
            return grid->setCellProperties(cells,.25f) && q.begin() &&
                   grid->buildNeighborhood(views.positionInvMass,2,q.cmd,VK_NULL_HANDLE,fluid,active.buffer) &&
                   generator->generateSmoothedPositions(views.positionInvMass,*grid,2,offset,q.cmd) &&
                   q.finish(ctx) && grid->getStatus()==expected;
        };
        if(!subset(1,grid->eGRID_OVERFLOW) || grid->getNumGridCellsInUse()!=2 || dst[1]!=guard) return false;
        indices[0]=1;
        if(!subset(limit,grid->eINVALID_INDEX) || dst[1]!=guard) return false;
        indices[0]=count;
        if(!subset(limit,grid->eINVALID_INDEX)) return false;
        indices[0]=3;
        if(!subset(limit,0) || dst[1].x!=2.140625f || dst[3].x!=2.234375f) return false;
        for(PxU32 i=0;i<count;++i) if(i!=1 && i!=3 && dst[i]!=guard) return false;
        data.position[1].x=PX_MAX_F32;
        if(!transfer(ctx,*buffer,data,true) || !subset(limit,grid->eINVALID_COORDINATE)) return false;
        data.position[1].x=2.125f;
        if(!transfer(ctx,*buffer,data,true) || !subset(limit,0)) return false;
        if(!q.begin() || !grid->buildNeighborhood(views.positionInvMass,0,q.cmd) ||
           !generator->generateSmoothedPositions(views.positionInvMass,*grid,0,offset,q.cmd) ||
           !q.finish(ctx) || grid->getStatus() || grid->getNumGridCellsInUse()) return false;
        if(!grid->setCellProperties(limit,.0625f) || !q.begin() ||
           !grid->buildNeighborhood(views.positionInvMass,2,q.cmd) ||
           !generator->generateSmoothedPositions(views.positionInvMass,*grid,2,offset,q.cmd) ||
           !q.finish(ctx) || grid->getStatus()) return false;
        std::printf("Smoothing fine grid diagnostic Vulkan %.9g %.9g, geometric %.9g %.9g\n",
                    dst[0].x,dst[1].x,2.015625f,2.109375f);
        if(dst[0].x!=2.015625f || dst[1].x!=2.109375f) return false;
#endif
        return true;
    };
    const bool ok=run();
    if(generator) generator->release();
    if(grid) grid->release();
    if(buffer) buffer->release();
#ifdef TEST_CUDA
    if(result) Ext::PxCudaHelpersExt::freePinnedHostBuffer(ctx,result);
#endif
    return ok;
}

bool sceneTest(PxPhysics& physics,Context& ctx,PxCpuDispatcher& cpu,Trace& trace,bool tgs)
{
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.gravity=PxVec3(0,-8,0);
    if(tgs) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=physics.createScene(desc);
    auto* system=physics.createPBDParticleSystem(ctx);
    auto* buffer=physics.createParticleBuffer(count+1,&ctx);
    auto* generator=PxGetPhysicsGpu()->createSmoothedPositionGenerator(&ctx,count+1);
    auto* result=Ext::PxCudaHelpersExt::allocPinnedHostBuffer<PxVec4>(ctx,count+1);
    PxSmoothedPositionCallback callback;
#else
    auto* scene=PxCreateVulkanScene(physics,desc,ctx);
    auto* system=PxCreateVulkanPBDParticleSystem(physics,ctx);
    auto* buffer=PxCreateVulkanParticleBuffer(physics,count+1,ctx);
    auto* generator=PxCreateVulkanSmoothedPositionGenerator(ctx,count+1);
#endif
    auto* material=physics.createPBDMaterial(.2f,.05f,0,.1f,.25f,.1f,.05f,0,0);
    auto run=[&]() {
        if(!scene || !system || !buffer || !generator || !material || !scene->addActor(*system)) return false;
        system->setSolverIterationCounts(4,1);
        system->setContactOffset(.125f);
        const PxParticlePhaseFlags self=PxParticlePhaseFlag::eParticlePhaseSelfCollide;
        const PxU32 fluid=system->createPhase(material,self|PxParticlePhaseFlag::eParticlePhaseFluid);
        const PxU32 solid=system->createPhase(material,self);
        Particles data;
        for(PxU32 i=0;i<count;++i)
        {
            data.position[i]=PxVec4(.1f*(i%32),.01f*(i%7),.1f*(i/32),1);
            data.velocity[i]=PxVec4(2,0,0,0);
            data.phase[i]=i%13?fluid:solid;
        }
        if(!transfer(ctx,*buffer,data,true)) return false;
        buffer->setNbActiveParticles(count);
        buffer->raiseFlags(PxParticleBufferFlag::eALL);
        system->addParticleBuffer(buffer);
#ifdef TEST_CUDA
        if(!result) return false;
        generator->setResultBufferHost(result);
        callback.initialize(generator);
        system->setParticleSystemCallback(&callback);
#else
        if(!generator->setResultBufferHost() || !PxSetVulkanParticleSystemCallback(*system,generator)) return false;
        const auto* result=generator->getSmoothedPositionsHost();
#endif
        constexpr PxU32 lengths[]={count,count,0,129,129,count};
        for(PxU32 n:lengths)
        {
            buffer->setNbActiveParticles(n);
            PxU32 error=0;
            if(!scene->simulate(1.f/60.f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
            if(!trace.compare(result,n)) return false;
            if(!n) continue;
            if(!transfer(ctx,*buffer,data,false)) return false;
            PxU32 moved=0;
            for(PxU32 i=0;i<n;++i)
            {
                if(result[i].w!=data.position[i].w) return false;
                if(result[i]==data.position[i]) continue;
                if(data.phase[i]!=fluid) return false;
                ++moved;
            }
            if(!moved) return false;
        }
#ifndef TEST_CUDA
        if(!PxSetVulkanParticleSystemCallback(*system,nullptr)) return false;
#endif
        return true;
    };
    const bool ok=run();
    if(system) system->release();
    if(buffer) buffer->release();
    if(material) material->release();
    if(scene) scene->release();
    if(generator) generator->release();
#ifdef TEST_CUDA
    if(result) Ext::PxCudaHelpersExt::freePinnedHostBuffer(ctx,result);
#endif
    return ok;
}
}

int main(int argc,char** argv)
{
    return utilityMain(argc,argv,"Smoothing",true,cloud,sceneTest);
}
