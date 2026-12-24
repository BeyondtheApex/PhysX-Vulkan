// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <gpu/PxPhysicsGpu.h>
#include <PxParticleNeighborhoodProvider.h>
#include <PxAnisotropy.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include <PxVulkanAnisotropy.h>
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

bool verify(const PxVec4* const axis[3],PxU32 n,float low,float high)
{
    for(PxU32 i=0;i<n;++i)
    {
        const PxVec3 x=axis[0][i].getXYZ(),y=axis[1][i].getXYZ(),z=axis[2][i].getXYZ();
        for(PxU32 k=0;k<3;++k)
        {
            const auto& column=axis[k][i];
            if(column.w<low || column.w>high || std::abs(column.getXYZ().magnitudeSquared()-1.f)>2e-6f) return false;
        }
        if(std::abs(x.dot(y))>1e-6f || std::abs(y.dot(z))>1e-6f || std::abs(z.dot(x))>1e-6f ||
           std::abs(x.cross(y).dot(z)-1.f)>2e-6f) return false;
    }
    return true;
}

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
    auto* generator=gpu->createAnisotropyGenerator(&ctx,count);
    auto* result=Ext::PxCudaHelpersExt::allocPinnedHostBuffer<PxVec4>(ctx,3*count);
#else
    auto* buffer=PxCreateVulkanParticleBuffer(physics,count+1,ctx);
    auto* grid=PxCreateVulkanParticleNeighborhoodProvider(ctx,count,offset,limit);
    auto* generator=PxCreateVulkanAnisotropyGenerator(ctx,count);
    Commands q{PxGetVulkanDevice(ctx)};
    RegressionAllocation external[3];
#endif
    auto run=[&]() {
        if(!buffer || !grid || !generator || grid->getCellSize()!=2.f*offset ||
           grid->getMaxGridCells()!=limit || grid->getMaxParticles()!=count ||
           generator->getMaxParticles()!=count || !generator->isEnabled()) return false;
#ifdef TEST_CUDA
        if(!result) return false;
        generator->setResultBufferHost(result,result+count,result+2*count);
#else
        for(auto& b:external) if(!b.init(q.gpu,16*count,true)) return false;
        if(!q.init() || !generator->setResultBufferHost() || !generator->setMaxParticles(count+1) ||
           !generator->setMaxParticles(count) || generator->setMaxParticles(0) ||
           generator->setResultBufferDevice(external[0].buffer,external[1].buffer,external[2].buffer,count-1) ||
           generator->setResultBufferDevice(external[0].buffer,external[1].buffer,external[0].buffer,count) ||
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
            const float scale=mode==0?1.f:(mode==1?2.5f:.35f);
            const float low=mode==2?.05f:.1f,high=mode==1?.4f:2.f;
            generator->setAnisotropyScale(scale);
            generator->setAnisotropyMin(low);
            generator->setAnisotropyMax(high);
            generator->setEnabled(mode!=1);
            if(generator->isEnabled()!=(mode!=1)) return false;
#ifndef TEST_CUDA
            if(mode==1 && (!generator->setResultBufferDevice(external[0].buffer,external[1].buffer,
               external[2].buffer,count) || generator->getAnisotropyHost(0) ||
               generator->setMaxParticles(count+1))) return false;
            if(mode==2 && !generator->setResultBufferHost()) return false;
#endif
            for(PxU32 n:lengths)
            {
#ifdef TEST_CUDA
                grid->buildNeighborhood(buffer->getPositionInvMasses(),n,nullptr,mode==1?buffer->getPhases():nullptr);
                generator->generateAnisotropy(buffer->getPositionInvMasses(),*grid,n,offset,nullptr);
                if(ctx.getCudaContext()->streamSynchronize(nullptr)) return false;
#else
                if(!q.begin() || !grid->buildNeighborhood(views.positionInvMass,n,q.cmd,mode==1?views.phase:VK_NULL_HANDLE) ||
                   !generator->generateAnisotropy(views.positionInvMass,*grid,n,offset,q.cmd) ||
                   !q.finish(ctx) || grid->getStatus()) return false;
#endif
                const PxVec4* axis[3];
                for(PxU32 j=0;j<3;++j)
                {
#ifdef TEST_CUDA
                    axis[j]=result+count*j;
#else
                    axis[j]=mode==1?static_cast<const PxVec4*>(external[j].mapped):generator->getAnisotropyHost(j);
#endif
                    if(!trace.compare(axis[j],n)) return false;
                }
                if(!verify(axis,n,.25f*low,.25f*high)) return false;
                if(n==1)
                {
                    const float r=.25f*low;
                    if(axis[0][0]!=PxVec4(1,0,0,r) || axis[1][0]!=PxVec4(0,1,0,r) ||
                       axis[2][0]!=PxVec4(0,0,1,r)) return false;
                }
                if(mode==0 && n>=4)
                {
                    // At x=2.125 the two neighbors at x=2 and one at
                    // x=2.25 have identical weights. Standard deviation
                    // along x is sqrt(2)/12; y,z use the lower clamp.
                    if(std::abs(axis[0][1].w-std::sqrt(2.f)/12.f)>1e-6f ||
                       axis[1][1].w!=.025f || axis[2][1].w!=.025f) return false;
                }
            }
        }
#ifndef TEST_CUDA
        // Independent rank-one probe. The occupied cells are separated by
        // two finer-grid cells on both x and y. The equal diagonal terms
        // give a 45 degree first rotation and two minimum radii.
        RegressionAllocation active;
        if(!active.init(q.gpu,12,true)) return false;
        const PxU32 subset[]={128,8,16};
        std::memcpy(active.mapped,subset,sizeof(subset));
        data.position[128]=PxVec4(0,0,0,1);
        data.position[8]=PxVec4(.0625f,.0625f,0,1);
        data.position[16]=PxVec4(-.0625f,-.0625f,0,1);
        if(!transfer(ctx,*buffer,data,true) || !grid->setCellProperties(limit,.03125f) ||
           !generator->setAnisotropyScale(1.f) || !generator->setAnisotropyMin(.1f) ||
           !q.begin() || !grid->buildNeighborhood(views.positionInvMass,3,q.cmd,VK_NULL_HANDLE,fluid,active.buffer) ||
           generator->generateAnisotropy(views.positionInvMass,*grid,2,offset,q.cmd) ||
           !generator->generateAnisotropy(views.positionInvMass,*grid,3,offset,q.cmd) ||
           !q.finish(ctx) || grid->getStatus() || grid->getNumGridCellsInUse()!=3) return false;
        const float r=std::sqrt(.5f);
        const auto x=generator->getAnisotropyHost(0)[128];
        const auto y=generator->getAnisotropyHost(1)[128];
        const auto z=generator->getAnisotropyHost(2)[128];
        if((x-PxVec4(r,r,0,r*.125f)).magnitude()>1e-6f ||
           (y-PxVec4(-r,r,0,.025f)).magnitude()>1e-6f || z!=PxVec4(0,0,1,.025f)) return false;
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
    auto* generator=PxGetPhysicsGpu()->createAnisotropyGenerator(&ctx,count+1);
    auto* result=Ext::PxCudaHelpersExt::allocPinnedHostBuffer<PxVec4>(ctx,3*(count+1));
    PxAnisotropyCallback callback;
#else
    auto* scene=PxCreateVulkanScene(physics,desc,ctx);
    auto* system=PxCreateVulkanPBDParticleSystem(physics,ctx);
    auto* buffer=PxCreateVulkanParticleBuffer(physics,count+1,ctx);
    auto* generator=PxCreateVulkanAnisotropyGenerator(ctx,count+1);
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
        generator->setResultBufferHost(result,result+count+1,result+2*(count+1));
        callback.initialize(generator);
        system->setParticleSystemCallback(&callback);
#else
        if(!generator->setResultBufferHost() || !PxSetVulkanParticleSystemCallback(*system,generator)) return false;
#endif
        constexpr PxU32 lengths[]={count,count,0,129,129,count};
        for(PxU32 n:lengths)
        {
            buffer->setNbActiveParticles(n);
            PxU32 error=0;
            if(!scene->simulate(1.f/60.f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
            const PxVec4* axis[3];
            for(PxU32 j=0;j<3;++j)
            {
#ifdef TEST_CUDA
                axis[j]=result+j*(count+1);
#else
                axis[j]=generator->getAnisotropyHost(j);
#endif
                if(!trace.compare(axis[j],n)) return false;
            }
            const float radius=2.f*system->getParticleContactOffset();
            if(!verify(axis,n,.1f*radius,2.f*radius)) return false;
            for(PxU32 i=0;i<n;i+=13)
            {
                if(axis[0][i]!=PxVec4(1,0,0,.1f*radius) || axis[1][i]!=PxVec4(0,1,0,.1f*radius) ||
                   axis[2][i]!=PxVec4(0,0,1,.1f*radius)) return false;
            }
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
    return utilityMain(argc,argv,"Anisotropy",false,cloud,sceneTest);
}
