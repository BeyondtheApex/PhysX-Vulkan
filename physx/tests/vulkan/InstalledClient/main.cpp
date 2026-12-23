// SPDX-License-Identifier: Apache-2.0
// Build the same scene against the original SDK with TEST_CUDA for comparison.
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#else
#ifdef PX_TEST_PARTICLE_CLIENT
#include "RegressionDevice.h"
#endif
#include <PxVulkanParticleBuffer.h>
#include <PxVulkanDirectGPUAPI.h>
#if !defined(PX_SUPPORT_VULKAN_PHYSX) || !defined(DISABLE_CUDA_PHYSX)
#error The Vulkan client requires the Vulkan SDK build without CUDA.
#endif
#endif
#include <PxPhysicsAPI.h>
#include <cstdio>

using namespace physx;
constexpr PxU32 count=1024;
struct Particles
{
    PxVec4 position[count],velocity[count];
    PxU32 phase[count];
};

#ifdef TEST_CUDA
using Context=PxCudaContextManager;
static bool transfer(Context& ctx,PxParticleBuffer& user,Particles& data,bool upload)
{
    ctx.acquireContext();
    auto copy=[&](void* dst,void* src,size_t size) {
        auto* driver=ctx.getCudaContext();
        const CUdeviceptr address=reinterpret_cast<CUdeviceptr>(dst);
        return !(upload?driver->memcpyHtoD(address,src,size):driver->memcpyDtoH(src,address,size));
    };
    const bool ok=copy(user.getPositionInvMasses(),data.position,sizeof(data.position)) &&
                  copy(user.getVelocities(),data.velocity,sizeof(data.velocity)) &&
                  copy(user.getPhases(),data.phase,sizeof(data.phase));
    ctx.releaseContext();
    return ok;
}
#else
using Context=PxVulkanContext;
struct Transfer
{
    VkDevice device;
    VkCommandPool pool=VK_NULL_HANDLE;
    VkFence fence=VK_NULL_HANDLE;
    VkBuffer staging=VK_NULL_HANDLE;
    VkDeviceMemory memory=VK_NULL_HANDLE;
    ~Transfer()
    {
        vkDestroyCommandPool(device,pool,nullptr);
        vkDestroyFence(device,fence,nullptr);
        vkDestroyBuffer(device,staging,nullptr);
        vkFreeMemory(device,memory,nullptr);
    }
};

static bool allocateReadback(Context& ctx,Transfer& temp,VkDeviceSize bytes)
{
    const auto gpu=PxGetVulkanDevice(ctx);
    const VkDevice device=gpu.device;
    VkBufferCreateInfo buf={};
    buf.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buf.size=bytes;
    buf.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if(vkCreateBuffer(device,&buf,nullptr,&temp.staging)!=VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device,temp.staging,&req);
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(gpu.physicalDevice,&props);
    const VkMemoryPropertyFlags flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryAllocateInfo info={};
    info.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    info.allocationSize=req.size;
    for(;info.memoryTypeIndex<props.memoryTypeCount;++info.memoryTypeIndex)
    {
        const auto i=info.memoryTypeIndex;
        if((req.memoryTypeBits&(1u<<i)) && (props.memoryTypes[i].propertyFlags&flags)==flags) break;
    }
    if(info.memoryTypeIndex==props.memoryTypeCount ||
       vkAllocateMemory(device,&info,nullptr,&temp.memory)!=VK_SUCCESS ||
       vkBindBufferMemory(device,temp.staging,temp.memory,0)!=VK_SUCCESS) return false;
    return true;
}

template<class User>
static bool transfer(Context& ctx,User& user,Particles& data,bool upload,PxU32 diffuse=0,
                     PxVec4* positions=nullptr,PxVec4* velocities=nullptr)
{
    const auto views=user.getVulkanViews();
    const auto gpu=PxGetVulkanDevice(ctx);
    const VkDevice device=gpu.device;
    Transfer temp{device};
    VkCommandPoolCreateInfo pool={};
    pool.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool.queueFamilyIndex=gpu.queueFamily;
    VkFenceCreateInfo fence={};
    fence.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkMemoryRequirements viewRequirements={};
    vkGetBufferMemoryRequirements(device,views.positionInvMass,&viewRequirements);
    if(viewRequirements.size<(count+1)*sizeof(PxVec4) || !views.velocity || !views.phase) return false;
    if(views.context!=&ctx || vkCreateCommandPool(device,&pool,nullptr,&temp.pool)!=VK_SUCCESS ||
       vkCreateFence(device,&fence,nullptr,&temp.fence)!=VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo alloc={};
    alloc.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc.commandPool=temp.pool;
    alloc.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount=1;
    VkCommandBuffer cmd;
    VkCommandBufferBeginInfo begin={};
    begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if(vkAllocateCommandBuffers(device,&alloc,&cmd)!=VK_SUCCESS || vkBeginCommandBuffer(cmd,&begin)!=VK_SUCCESS) return false;
    const VkDeviceSize bytes=sizeof(data)+32ull*diffuse;
    if(diffuse && (upload || !positions || !velocities || !views.diffusePositionLife || !views.diffuseVelocity)) return false;
    if(!upload && !allocateReadback(ctx,temp,bytes)) return false;
    auto copy=[&](VkBuffer buffer,const void* values,VkDeviceSize size,VkDeviceSize offset) {
        if(upload) vkCmdUpdateBuffer(cmd,buffer,0,size,values);
        else
        {
            const VkBufferCopy region={0,offset,size};
            vkCmdCopyBuffer(cmd,buffer,temp.staging,1,&region);
        }
    };
    copy(views.positionInvMass,data.position,sizeof(data.position),offsetof(Particles,position));
    copy(views.velocity,data.velocity,sizeof(data.velocity),offsetof(Particles,velocity));
    copy(views.phase,data.phase,sizeof(data.phase),offsetof(Particles,phase));
    if(diffuse)
    {
        copy(views.diffusePositionLife,positions,16ull*diffuse,sizeof(data));
        copy(views.diffuseVelocity,velocities,16ull*diffuse,sizeof(data)+16ull*diffuse);
    }
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask=upload?VK_ACCESS_MEMORY_READ_BIT:VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,
        upload?VK_PIPELINE_STAGE_ALL_COMMANDS_BIT:VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);
    VkSubmitInfo submit={};
    submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount=1;
    submit.pCommandBuffers=&cmd;
    if(vkEndCommandBuffer(cmd)!=VK_SUCCESS || PxSubmitVulkan(ctx,submit,temp.fence)!=VK_SUCCESS ||
       vkWaitForFences(device,1,&temp.fence,VK_TRUE,UINT64_MAX)!=VK_SUCCESS) return false;
    if(!upload)
    {
        void* mapped=nullptr;
        if(vkMapMemory(device,temp.memory,0,bytes,0,&mapped)!=VK_SUCCESS) return false;
        PxMemCopy(&data,mapped,sizeof(data));
        if(diffuse)
        {
            const auto* src=static_cast<const PxU8*>(mapped)+sizeof(data);
            PxMemCopy(positions,src,16ull*diffuse);
            PxMemCopy(velocities,src+16ull*diffuse,16ull*diffuse);
        }
        vkUnmapMemory(device,temp.memory);
    }
    return true;
}
#endif

#include "ParticleCallbacks.h"
#include "ParticleDiffuse.h"

static bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,bool tgs,bool pairs,bool fluid,FILE* trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.gravity=PxVec3(0,-8,0);
    if(tgs) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
    auto* system=sdk.createPBDParticleSystem(ctx);
    auto* user=sdk.createParticleBuffer(count+1,&ctx);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
    auto* system=PxCreateVulkanPBDParticleSystem(sdk,ctx);
    auto* user=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
#endif
    auto* material=fluid?sdk.createPBDMaterial(.2f,.05f,0,.1f,.25f,.1f,.05f,0,0)
                        :sdk.createPBDMaterial(.2f,0,0,.1f,0,0,0,0,0);
    auto simulate=[&]() {
        if(!scene || !system || !user || !material || !scene->addActor(*system)) return false;
        system->setSolverIterationCounts(4,1);
        system->setContactOffset(.125f);
        PxParticlePhaseFlags flags=PxParticlePhaseFlag::eParticlePhaseSelfCollide;
        if(fluid) flags|=PxParticlePhaseFlag::eParticlePhaseFluid;
        const PxU32 phase=system->createPhase(material,flags);
        Particles data;
        for(PxU32 i=0;i<count;++i)
        {
            const float spacing=pairs?.1f:.5f;
            data.position[i]=fluid ? PxVec4(spacing*(i%32),.01f*(i%7),spacing*(i/32),1)
                                   : PxVec4(.5f*(i%32)-(pairs&&(i&1)?.375f:0.f),0,.5f*(i/32),1);
            data.velocity[i]=PxVec4(2,0,0,0);
            data.phase[i]=phase;
        }
        if(material->getFriction()!=.2f || sdk.getNbPBDMaterials()!=1 || !transfer(ctx,*user,data,true)) return false;
        user->setNbActiveParticles(count);
        user->raiseFlags(PxParticleBufferFlag::eALL);
        system->addParticleBuffer(user);
        const PxU32 frames=fluid?32u:8u;
        for(PxU32 frame=1;frame<=frames;++frame)
        {
            PxU32 error=0;
            if(!scene->simulate(fluid?1.f/60.f:.125f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
            if(!transfer(ctx,*user,data,false)) return false;
            if(trace && std::fwrite(&data,sizeof(data),1,trace)!=1) return false;
            const float f=float(frame);
            const float y=-f*(f+(tgs?.25f:1.f))/16.f;
            for(PxU32 i=0;i<count;++i)
            {
                const auto& p=data.position[i];
                const auto& v=data.velocity[i];
                if(fluid)
                {
                    if(!p.isFinite() || !v.isFinite() || p.w!=1 || data.phase[i]!=phase) return false;
                    if(i==0 && (p.y>=0 || v.y>=0)) return false;
                    continue;
                }
                const float freeX=.5f*(i%32)+f*.25f;
                const bool horizontal=pairs ? ((i&1)?(p.x>freeX-.375f && v.x>2):(p.x<freeX && v.x<2))
                                             :(p.x==freeX && v.x==2);
                if(!horizontal || !p.isFinite() || !v.isFinite() || p.y!=y || p.z!=.5f*(i/32) || p.w!=1 ||
                   v.y!=-f || v.z!=0 || data.phase[i]!=phase)
                {
                    std::printf("TGS=%d frame %u particle %u got p=(%g,%g,%g,%g) v=(%g,%g,%g) phase=%u expected y=%g\n",
                        int(tgs),frame,i,p.x,p.y,p.z,p.w,v.x,v.y,v.z,data.phase[i],y);
                    return false;
                }
            }
        }
        const char* name=fluid?(pairs?"dense fluid":"sparse fluid"):(pairs?"pairs":"free");
        std::printf("Particle client %s %s: 1024 particles x %u frames passed\n",tgs?"TGS":"PGS",name,frames);
        return true;
    };
    const bool ok=simulate();
    if(system) system->release();
    if(user) user->release();
    if(material) material->release();
    if(scene) scene->release();
    return ok;
}

int main(int argc,char** argv)
{
#ifdef PX_TEST_PARTICLE_CLIENT
    if(!regressionDevice::parse(argc,argv,2)) return 3;
    regressionDevice::config.enableValidation=true;
#endif
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
#ifdef TEST_CUDA
    struct LocalGpuModule : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } module;
    PxSetPhysXGpuLoadHook(&module);
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
#elif defined(PX_TEST_PARTICLE_CLIENT)
    auto* context=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(context) regressionDevice::report(*context);
#else
    auto* context=PxCreateVulkanContext(*foundation);
#endif
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    bool ok=physics && context && cpu;
    FILE* trace=nullptr;
    if(argc>1)
    {
#ifdef _MSC_VER
        if(fopen_s(&trace,argv[1],"wb")!=0) ok=false;
#else
        if(!(trace=std::fopen(argv[1],"wb"))) ok=false;
#endif
    }
    if(ok)
    {
        ok=indexTest(*physics,*context,*cpu);
        for(int i=0;i<8;++i)
            ok&=run(*physics,*context,*cpu,(i&1)!=0,(i&2)!=0,i>=4,trace);
        for(int i=0;i<2;++i)
            ok&=runCallbacks(*physics,*context,*cpu,i!=0,true,trace);
        for(int i=0;i<6;++i)
            ok&=runDiffuse(*physics,*context,*cpu,(i&1)!=0,trace,i/2);
    }
    if(trace && std::fclose(trace)!=0) ok=false;
#ifndef TEST_CUDA
    if(ok) std::printf("Installed PhysX Vulkan particle client passed on %s\n",context->getDeviceName());
#endif
    if(cpu) cpu->release();
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}
