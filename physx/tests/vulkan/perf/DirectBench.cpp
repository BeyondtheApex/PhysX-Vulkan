// SPDX-License-Identifier: Apache-2.0
// One sample = write -> reverse-index read -> full host readback.
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include "RegressionAllocation.h"
#endif
#include "Bench.h"
#include <atomic>

using namespace physx;
namespace {
static_assert(sizeof(PxVec3)==12 && sizeof(PxU32)==4,"Direct records");
using Write=PxRigidDynamicGPUAPIWriteType;
using Read=PxRigidDynamicGPUAPIReadType;

struct Errors : PxDefaultErrorCallback
{
    std::atomic<bool> failed{false};
    void reportError(PxErrorCode::Enum code,const char* msg,const char* file,int line) override
    {
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        PxDefaultErrorCallback::reportError(code,msg,file,line);
    }
};

#ifdef TEST_CUDA
using Context=PxCudaContextManager;
struct Chain
{
    using C=Ext::PxCudaHelpersExt;
    Context& ctx;
    PxU32 n;
    PxVec3* values=nullptr;
    PxU32* indices=nullptr;
    CUevent wrote=nullptr,read=nullptr;
    std::vector<PxVec3> result;
    static constexpr unsigned statusBytes=0;
    Chain(Context& c,PxU32 count):ctx(c),n(count),result(n) {}
    ~Chain()
    {
        C::freeDeviceBuffer(ctx,values);
        C::freeDeviceBuffer(ctx,indices);
        PxScopedCudaLock lock(ctx);
        if(wrote) ctx.getCudaContext()->eventDestroy(wrote);
        if(read) ctx.getCudaContext()->eventDestroy(read);
    }
    bool init(const PxU32* ids,const PxVec3* inputs,bool)
    {
        values=C::allocDeviceBuffer<PxVec3>(ctx,3*n);
        indices=C::allocDeviceBuffer<PxU32>(ctx,2*n);
        PxScopedCudaLock lock(ctx);
        auto* driver=ctx.getCudaContext();
        return values && indices && !driver->eventCreate(&wrote,0) && !driver->eventCreate(&read,0)
            && !driver->memcpyHtoD(reinterpret_cast<CUdeviceptr>(indices),ids,8*n)
            && !driver->memcpyHtoD(reinterpret_cast<CUdeviceptr>(values),inputs,24*n)
            && !driver->streamSynchronize(nullptr);
    }
    const void* step(PxScene& scene,PxU32 bank)
    {
        auto& api=scene.getDirectGPUAPI();
        if(!api.setRigidDynamicData(values+n*bank,indices,Write::eLINEAR_VELOCITY,n,nullptr,wrote)) return nullptr;
        const bool ok=api.getRigidDynamicData(values+2*n,indices+n,Read::eLINEAR_VELOCITY,n,wrote,read);
        PxScopedCudaLock lock(ctx);
        auto* driver=ctx.getCudaContext();
        if(driver->eventSynchronize(ok?read:wrote) || !ok ||
           driver->memcpyDtoH(result.data(),reinterpret_cast<CUdeviceptr>(values+2*n),12*n)) return nullptr;
        return result.data();
    }
};
#else
using Context=PxVulkanContext;
struct Chain
{
    Context& ctx;
    const PxU32 n;
    const VkDevice device;
    RegressionAllocation indices,values,host;
    VkCommandPool pool=VK_NULL_HANDLE;
    VkCommandBuffer download=VK_NULL_HANDLE;
    VkFence fence=VK_NULL_HANDLE;
    VkSemaphore wrote=VK_NULL_HANDLE,read=VK_NULL_HANDLE;
    bool pending=false;
    static constexpr unsigned statusBytes=8;
    Chain(Context& c,PxU32 count):ctx(c),n(count),device(PxGetVulkanDevice(c).device) {}
    ~Chain()
    {
        if(pending) vkDeviceWaitIdle(device);
        vkDestroySemaphore(device,wrote,nullptr);
        vkDestroySemaphore(device,read,nullptr);
        vkDestroyFence(device,fence,nullptr);
        vkDestroyCommandPool(device,pool,nullptr);
    }
    bool submitAndWait(VkCommandBuffer cmd,bool afterRead)
    {
        VkSubmitInfo submit={};
        submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount=1;
        submit.pCommandBuffers=&cmd;
        const VkPipelineStageFlags stage=VK_PIPELINE_STAGE_TRANSFER_BIT;
        submit.waitSemaphoreCount=afterRead?1u:0u;
        submit.pWaitSemaphores=&read;
        submit.pWaitDstStageMask=&stage;
        if(vkResetFences(device,1,&fence)!=VK_SUCCESS || PxSubmitVulkan(ctx,submit,fence)!=VK_SUCCESS) return false;
        pending=true;
        if(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX)!=VK_SUCCESS) return false;
        pending=false;
        return true;
    }
    bool init(const PxU32* ids,const PxVec3* inputs,bool cached)
    {
        const auto d=PxGetVulkanDevice(ctx);
        if(!indices.init(d,8*n,false) || !values.init(d,36*n+statusBytes,false) || !host.init(d,32*n,true,cached)) return false;
        if(cached) std::printf("Readback flags=0x%x\n",unsigned(host.properties));
        VkSemaphoreCreateInfo si={};
        si.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkFenceCreateInfo fi={};
        fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkCommandPoolCreateInfo pi={};
        pi.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pi.queueFamilyIndex=d.queueFamily;
        if(vkCreateSemaphore(device,&si,nullptr,&wrote)!=VK_SUCCESS ||
           vkCreateSemaphore(device,&si,nullptr,&read)!=VK_SUCCESS ||
           vkCreateFence(device,&fi,nullptr,&fence)!=VK_SUCCESS ||
           vkCreateCommandPool(device,&pi,nullptr,&pool)!=VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo ai={};
        ai.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool=pool;
        ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount=2;
        VkCommandBuffer commands[2];
        if(vkAllocateCommandBuffers(device,&ai,commands)!=VK_SUCCESS) return false;
        auto upload=commands[0];
        download=commands[1];
        VkCommandBufferBeginInfo bi={};
        bi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if(vkBeginCommandBuffer(upload,&bi)!=VK_SUCCESS) return false;
        std::memcpy(host.mapped,ids,8*n);
        std::memcpy(static_cast<PxU8*>(host.mapped)+8*n,inputs,24*n);
        const VkBufferCopy idsRegion={0,0,8*n},dataRegion={8*n,0,24*n};
        vkCmdCopyBuffer(upload,host.buffer,indices.buffer,1,&idsRegion);
        vkCmdCopyBuffer(upload,host.buffer,values.buffer,1,&dataRegion);
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(upload,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        if(vkEndCommandBuffer(upload)!=VK_SUCCESS || !submitAndWait(upload,false) ||
           vkBeginCommandBuffer(download,&bi)!=VK_SUCCESS) return false;
        const VkBufferCopy copy={24*n,0,12*n+statusBytes};
        vkCmdCopyBuffer(download,values.buffer,host.buffer,1,&copy);
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(download,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        return vkEndCommandBuffer(download)==VK_SUCCESS;
    }
    const void* step(PxScene& scene,PxU32 bank)
    {
        PxVulkanRigidWrite w;
        PxVulkanRigidRead r;
        r.count=w.count=n;
        r.indices=w.indices=indices.buffer;
        r.indexBytes=w.indexBytes=8*n;
        r.indexOffset=4*n;
        r.data=w.data=values.buffer;
        r.dataBytes=w.dataBytes=36*n+statusBytes;
        w.offsets[Write::eLINEAR_VELOCITY]=12*n*bank;
        r.offsets[Read::eLINEAR_VELOCITY]=24*n;
        w.statusOffset=36*n;
        r.statusOffset=36*n+4;
        w.signal=r.wait=wrote;
        r.signal=read;
        if(!PxSubmitVulkanRigidDynamicWrite(scene,ctx,w)) return nullptr;
        pending=true;
        if(!PxGetVulkanRigidDynamicData(scene,ctx,r) || !submitAndWait(download,true)) return nullptr;
        auto* status=static_cast<const PxU32*>(host.mapped)+3*n;
        if(status[0] || status[1])
        {
            std::printf("Direct status write=%u read=%u\n",status[0],status[1]);
            return nullptr;
        }
        return host.mapped;
    }
};
#endif

struct World
{
    PxScene* scene=nullptr;
    PxMaterial* mat=nullptr;
    std::vector<PxRigidDynamic*> bodies;
    ~World()
    {
        for(auto*& actor:bodies) PX_RELEASE(actor);
        PX_RELEASE(mat);
        PX_RELEASE(scene);
    }
};

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,const bench::Options& o)
{
    const PxU32 n=o.count;
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_DIRECT_GPU_API|PxSceneFlag::eDISABLE_SLEEPING;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=o.tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.gravity=PxVec3(0);
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
    w.mat=sdk.createMaterial(.2f,.1f,0);
    if(!w.mat || !w.scene) return false;
    w.bodies.resize(n);
    for(PxU32 i=0;i<n;++i)
    {
        auto* b=w.bodies[i]=sdk.createRigidDynamic(PxTransform(float(i%256),0,float(i/256)));
        if(!b || !PxRigidActorExt::createExclusiveShape(*b,PxSphereGeometry(.125f),*w.mat) ||
           !w.scene->addActor(*b)) return false;
    }
    PxU32 error=0;
    if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&error) || error) return false;
    std::vector<PxU32> ids(2*n);
    std::vector<PxVec3> input(2*n),expected(2*n);
    for(PxU32 i=0;i<n;++i)
    {
        const auto id=w.bodies[i]->getGPUIndex();
        if(id==PX_MAX_U32) return false;
        ids[i]=ids[2*n-1-i]=id;
        for(PxU32 bank=0;bank<2;++bank)
            input[bank*n+i]=expected[bank*n+n-1-i]=PxVec3(float(i+1)/1024.f,bank?-1.f:1.f,.125f);
    }
    Chain chain(ctx,n);
    if(!chain.init(ids.data(),input.data(),!std::strcmp(o.scene,"directcached"))) return false;
    bench::Timer timer(o);
    for(PxU32 i=0;i<o.frames+o.warmup;++i)
    {
        const PxU32 bank=i&1;
        timer.begin(ctx);
        const void* actual=chain.step(*w.scene,bank);
        timer.end();
        if(!actual || std::memcmp(actual,expected.data()+bank*n,12*n))
        {
            std::printf("Direct transfer or bit comparison failed at frame %u\n",i);
            return false;
        }
    }
    timer.report(ctx,o);
    std::printf("STATE bodies=%u init_upload_B=%u frame_download_B=%u direct_write_B=%u "
                "direct_read_B=%u direct_indices_B=%u checked_vectors=%llu\n",
                n,32*n,12*n+Chain::statusBytes,12*n,12*n,8*n,1ull*n*(o.warmup+o.frames));
    return true;
}
}

int main(int argc,char** argv)
{
    bench::Options o;
    if(!o.parse(argc,argv) || (std::strcmp(o.scene,"direct") && std::strcmp(o.scene,"directcached")) || o.count>50000) return 2;
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    struct Hook final : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* ctx=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=ctx && ctx->contextIsValid();
#else
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    bool ok=ctx!=nullptr;
    if(ok)
    {
        regressionDevice::report(*ctx);
        if(o.diag || o.check) PxSetVulkanComputeStatisticsEnabled(*ctx,true);
    }
#endif
    ok=ok && sdk && cpu && run(*sdk,*ctx,*cpu,o);
#ifndef TEST_CUDA
    if(ctx && (o.diag || o.check))
    {
        const auto stats=PxGetVulkanComputeStatistics(*ctx);
        PxSetVulkanComputeStatisticsEnabled(*ctx,false);
        std::printf("Released device_B=%llu mapped_B=%llu\n",
                    (unsigned long long)stats.deviceBytes,(unsigned long long)stats.mappedBytes);
        if(stats.deviceBytes || stats.mappedBytes) ok=false;
    }
#endif
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    foundation->release();
    return ok && !errors.failed?0:1;
}
