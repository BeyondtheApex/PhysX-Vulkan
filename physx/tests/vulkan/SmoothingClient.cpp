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
constexpr PxU32 count=1024;
#include "InstalledClient/ParticleIO.h"

struct Trace
{
    FILE* file;
    PxU32 samples=0,changed=0,bitChanges=0,errors=0;
    float peak=0;
    bool compare(const PxVec4* result,PxU32 n)
    {
        if(!result) return false;
        for(PxU32 i=0;i<n;++i) if(!result[i].isFinite()) return false;
#ifdef TEST_CUDA
        samples+=4*n;
        return std::fwrite(result,sizeof(PxVec4),n,file)==n;
#else
        PxVec4 expected[count];
        if(std::fread(expected,sizeof(PxVec4),n,file)!=n) return false;
        for(PxU32 i=0;i<n;++i)
        {
            if(!expected[i].isFinite()) return false;
            for(PxU32 k=0;k<4;++k)
            {
                const float d=std::abs(expected[i][k]-result[i][k]);
                if(d>peak) peak=d;
                const bool different=std::memcmp(&expected[i][k],&result[i][k],sizeof(float))!=0;
                if(different) ++bitChanges;
                if(d!=0.f) ++changed;
                if(d>1e-6f || (k==3 && different))
                {
                    if(!errors) std::printf("Smoothing first difference %u CUDA %.9g Vulkan %.9g\n",
                                           samples,expected[i][k],result[i][k]);
                    ++errors;
                }
                ++samples;
            }
        }
        return true;
#endif
    }
};

#ifndef TEST_CUDA
struct Commands
{
    PxVulkanDevice gpu;
    VkCommandPool pool=VK_NULL_HANDLE;
    VkCommandBuffer cmd=VK_NULL_HANDLE;
    VkFence fence=VK_NULL_HANDLE;
    ~Commands()
    {
        vkDestroyCommandPool(gpu.device,pool,nullptr);
        vkDestroyFence(gpu.device,fence,nullptr);
    }
    bool init()
    {
        VkCommandPoolCreateInfo pc={};
        pc.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pc.queueFamilyIndex=gpu.queueFamily;
        VkFenceCreateInfo fc={};
        fc.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if(vkCreateCommandPool(gpu.device,&pc,nullptr,&pool) || vkCreateFence(gpu.device,&fc,nullptr,&fence))
            return false;
        VkCommandBufferAllocateInfo a={};
        a.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        a.commandPool=pool;
        a.commandBufferCount=1;
        return vkAllocateCommandBuffers(gpu.device,&a,&cmd)==VK_SUCCESS;
    }
    bool begin()
    {
        VkCommandBufferBeginInfo beginInfo={};
        beginInfo.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        return !vkResetCommandPool(gpu.device,pool,0) && !vkBeginCommandBuffer(cmd,&beginInfo);
    }
    bool finish(Context& ctx)
    {
        VkSubmitInfo submit={};
        submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount=1;
        submit.pCommandBuffers=&cmd;
        return !vkEndCommandBuffer(cmd) && !vkResetFences(gpu.device,1,&fence) &&
               !PxSubmitVulkan(ctx,submit,fence) && !vkWaitForFences(gpu.device,1,&fence,VK_TRUE,UINT64_MAX);
    }
};
#endif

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
#ifdef TEST_CUDA
    if(argc!=2) return 1;
    constexpr auto mode="wb";
#else
    if(!regressionDevice::parse(argc,argv,2)) return 1;
    constexpr auto mode="rb";
#endif
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    struct Hook final : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
#ifdef TEST_CUDA
    auto* ctx=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=ctx && ctx->contextIsValid() && PxGetPhysicsGpu();
#else
    regressionDevice::config.enableValidation=true;
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    bool ok=ctx!=nullptr;
#endif
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    Trace trace={};
    ok=ok && cpu && physics && !fopen_s(&trace.file,argv[1],mode) && cloud(*physics,*ctx,trace);
    if(ok) std::printf("Smoothing cloud: %u components\n",trace.samples);
    for(PxU32 i=0;i<2 && ok;++i) ok=sceneTest(*physics,*ctx,*cpu,trace,i!=0);
#ifndef TEST_CUDA
    if(ok && (std::fgetc(trace.file)!=EOF || std::ferror(trace.file))) ok=false;
#endif
    if(trace.file && std::fclose(trace.file)) ok=false;
    std::printf("Smoothing full: %u components, %u changed, %u outliers, peak %.9g, %u bit differences\n",
                trace.samples,trace.changed,trace.errors,trace.peak,trace.bitChanges);
    if(cpu) cpu->release();
    if(ctx) ctx->release();
    if(physics) physics->release();
    foundation->release();
    return ok && !trace.errors?0:2;
}
