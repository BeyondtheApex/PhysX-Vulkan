// SPDX-License-Identifier: Apache-2.0
// Interleave renderer publications and independent blocking diagnostics.
#include <PxPhysicsAPI.h>
#include "RegressionDevice.h"
#include "RegressionAllocation.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <exception>
#include <thread>

namespace {
using namespace physx;
using Clock=std::chrono::steady_clock;
struct Errors final : PxErrorCallback {
    std::atomic_bool failed{false};
    void reportError(PxErrorCode::Enum,const char* text,const char*,int) override {
        std::fprintf(stderr,"%s\n",text);
        failed=true;
    }
} errors;
struct Count final : PxAllocatorCallback {
    PxDefaultAllocator base;
    std::atomic_size_t total{0};
    void* allocate(size_t bytes,const char* type,const char* source,int line) override {
        auto* mem=static_cast<unsigned char*>(base.allocate(bytes+16,type,source,line));
        if(!mem) return nullptr;
        std::memcpy(mem,&bytes,sizeof(bytes));
        total+=bytes;
        return mem+16;
    }
    void deallocate(void* raw) override {
        if(!raw) return;
        auto* mem=static_cast<unsigned char*>(raw)-16;
        size_t bytes;
        std::memcpy(&bytes,mem,sizeof(bytes));
        total-=bytes;
        base.deallocate(mem);
    }
} allocations;
void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
struct Host {
    PxFoundation* foundation=nullptr;
    PxPhysics* sdk=nullptr;
    PxVulkanContext* gpu=nullptr;
    PxDefaultCpuDispatcher* cpu=nullptr;
    PxMaterial* mat=nullptr;
    void open() {
        foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocations,errors);
        check(foundation,"foundation");
        sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
        gpu=PxCreateVulkanContext(*foundation,regressionDevice::config);
        cpu=PxDefaultCpuDispatcherCreate(2);
        check(sdk && cpu && gpu,"SDK startup");
        PxSetVulkanComputeStatisticsEnabled(*gpu,true);
        regressionDevice::report(*gpu);
        mat=sdk->createMaterial(.3f,.25f,.05f);
        check(mat,"material");
    }
    ~Host() { PX_RELEASE(mat);PX_RELEASE(cpu);PX_RELEASE(sdk);PX_RELEASE(gpu);PX_RELEASE(foundation); }
};
struct Row { PxTransform pose;PxVec3 linear,angular;PxU32 status; };
static_assert(sizeof(Row)==56,"pose layout");
struct World {
    PxScene* scene=nullptr;
    PxRigidDynamic* actor=nullptr;
    VkDevice device=VK_NULL_HANDLE;
    VkSemaphore semaphore=VK_NULL_HANDLE;
    RegressionAllocation ids,views,cpu;
    PxVulkanRigidRead query;
    PxVulkanContext* ctx=nullptr;
    float x=0;
    void create(Host& host,PxU32 index) {
        ctx=host.gpu;
        const auto d=PxGetVulkanDevice(*ctx);
        device=d.device;
        PxSceneDesc setup(host.sdk->getTolerancesScale());
        setup.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_DIRECT_GPU_API|PxSceneFlag::eDISABLE_SLEEPING;
        setup.broadPhaseType=PxBroadPhaseType::eGPU;
        setup.cpuDispatcher=host.cpu;
        setup.gravity=PxVec3(0.f,-9.81f,0.f);
        setup.solverType=index&1 ? PxSolverType::eTGS : PxSolverType::ePGS;
        setup.filterShader=PxDefaultSimulationFilterShader;
        scene=PxCreateVulkanScene(*host.sdk,setup,*ctx);
        x=.5f*float(index+1);
        actor=host.sdk->createRigidDynamic(PxTransform(x,2.f,0.f));
        check(scene && actor && PxRigidActorExt::createExclusiveShape(*actor,PxSphereGeometry(.03f),*host.mat),"actor");
        check(scene->addActor(*actor),"add actor");
        check(ids.init(d,4,true) && views.init(d,sizeof(Row),true) && cpu.init(d,sizeof(Row),true),"buffers");
        VkSemaphoreCreateInfo ci{};
        ci.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        check(vkCreateSemaphore(device,&ci,nullptr,&semaphore)==VK_SUCCESS,"semaphore");
        query.count=1;query.indices=ids.buffer;query.indexBytes=4;
        query.offsets[PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE]=offsetof(Row,pose);
        query.offsets[PxRigidDynamicGPUAPIReadType::eLINEAR_VELOCITY]=offsetof(Row,linear);
        query.offsets[PxRigidDynamicGPUAPIReadType::eANGULAR_VELOCITY]=offsetof(Row,angular);
        query.statusOffset=offsetof(Row,status);query.dataBytes=sizeof(Row);
    }
    void publish() {
        check(scene->simulate(1.f/120.f) && scene->fetchResults(true),"solve");
        *static_cast<PxU32*>(ids.mapped)=actor->getGPUIndex();
        auto q=query;
        q.data=views.buffer;q.signal=semaphore;
        check(PxGetVulkanRigidDynamicData(*scene,*ctx,q),"asynchronous pose request");
        const VkPipelineStageFlags stage=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo end{};
        end.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        end.waitSemaphoreCount=1;end.pWaitSemaphores=&semaphore;end.pWaitDstStageMask=&stage;
        check(PxSubmitVulkan(*ctx,end)==VK_SUCCESS,"consume pose signal");
    }
    void read() {
        auto q=query;
        q.data=cpu.buffer;
        check(PxGetVulkanRigidDynamicData(*scene,*ctx,q),"blocking inspection");
        const auto a=*static_cast<const Row*>(views.mapped),b=*static_cast<const Row*>(cpu.mapped);
        check(!a.status && !b.status && a.pose.isValid() && b.pose.isValid() &&
              std::abs(a.pose.p.x-x)<.0001f && std::abs(b.pose.p.x-x)<.0001f &&
              (a.pose.p-b.pose.p).magnitude()<.0001f && a.linear.y<-.01f &&
              (a.linear-b.linear).magnitude()<.0001f && (a.angular-b.angular).magnitude()<.0001f,
              "stale world or diagnostic");
    }
    void retry() {
        auto q=query;
        q.data=cpu.buffer;
        q.dataBytes=8;
        check(!PxGetVulkanRigidDynamicData(*scene,*ctx,q),"accepted undersized output");
        q.dataBytes=sizeof(Row);
        *static_cast<PxU32*>(ids.mapped)=PX_MAX_U32;
        const auto before=*static_cast<const Row*>(cpu.mapped);
        check(!PxGetVulkanRigidDynamicData(*scene,*ctx,q),"accepted stale ID");
        const auto after=*static_cast<const Row*>(cpu.mapped);
        check(after.status==(1u<<24) && (before.pose.p-after.pose.p).isZero(),"invalid ID wrote state");
        *static_cast<PxU32*>(ids.mapped)=actor->getGPUIndex();
        read();
    }
    ~World() {
        PX_RELEASE(actor);
        PX_RELEASE(scene);
        if(device) vkDeviceWaitIdle(device); // retire any client wait on semaphore
        if(semaphore) vkDestroySemaphore(device,semaphore,nullptr);
    }
};
void mark(const Host& host,const char* point,PxU32 round,PxU32 index,double us=0) {
    const auto s=PxGetVulkanComputeStatistics(*host.gpu);
    std::printf("%u,%u,%s,%zu,%llu,%llu,%llu,%llu,%.3f\n",round,index,point,
                allocations.total.load(),s.deviceBytes,s.mappedBytes,s.peakDeviceBytes,s.peakMappedBytes,us);
}
bool run() {
    bool stable=true;
    Host host;
    host.open();
    std::puts("round,scene,phase,allocator,local,mapped,peak_local,peak_mapped,request_us");
    for(PxU32 round=0;round<3;++round) {
        mark(host,"begin",round,0);
        {
            World group[4];
            for(PxU32 i=0;i<4;i++) {
                group[i].create(host,i);
                group[i].publish();
            }
            check(vkDeviceWaitIdle(PxGetVulkanDevice(*host.gpu).device)==VK_SUCCESS,"flush");
            mark(host,"initial",round,0);
            for(PxU32 i=0;i<4;i++) {
                group[i].read();group[i].retry();
                mark(host,"inspect",round,i);
            }
            const auto warm=PxGetVulkanComputeStatistics(*host.gpu);
            for(PxU32 tick=0;tick<16;++tick) for(PxU32 j=0;j<4;j++) {
                const PxU32 i=(tick+j)%4;
                group[i].publish();
                const auto start=Clock::now();
                group[i].read();
                mark(host,"repeat",round,i,std::chrono::duration<double,std::micro>(Clock::now()-start).count());
            }
            const auto used=PxGetVulkanComputeStatistics(*host.gpu);
            if (used.mappedBytes>warm.mappedBytes || used.deviceBytes>warm.deviceBytes) stable=false;
            // Tear down with a completed or outstanding visual request.
            group[1].publish();
        }
        mark(host,"released",round,0);
        const auto after=PxGetVulkanComputeStatistics(*host.gpu);
        check(!after.mappedBytes && !after.deviceBytes,"scene buffers survived release");
    }
    return stable;
}
#include "SceneReadBatch.h"
#include "SceneBufferReuse.h"
#include "SceneReadTimeline.h"
}
int main(int argc,char** argv) try {
    if(!regressionDevice::parse(argc,argv,2)) return 1;
    if(!std::strcmp(argv[1],"--timeline")) {
        regressionDevice::config.enableValidation=true;
        const bool ran=testSceneTimeline();
        check(!errors.failed && !allocations.total.load(),"SDK lifetime or validation");
        if(!ran) {
            std::puts("SKIP timeline semaphores unavailable");
            return 77;
        }
        std::puts("PASS borrowed timeline and scene teardown");
        return 0;
    }
    if(!std::strcmp(argv[1],"--reuse")) {
        regressionDevice::config.enableValidation=true;
        testReuse();
        check(!errors.failed && !allocations.total.load(),"SDK lifetime or validation");
        std::puts("PASS scene buffer reuse");
        return 0;
    }
    if(!std::strcmp(argv[1],"--batch")) {
        regressionDevice::config.enableValidation=true;
        testBatch();
        check(!errors.failed && !allocations.total.load(),"SDK lifetime or validation");
        std::puts("PASS scene batch");
        return 0;
    }
    if(std::strcmp(argv[1],"--validate") && std::strcmp(argv[1],"--timing")) return 1;
    regressionDevice::config.enableValidation=!std::strcmp(argv[1],"--validate");
    const bool stable=run();
    std::printf("remaining allocator bytes=%zu\n",allocations.total.load());
    check(!allocations.total.load() && !errors.failed,"SDK error or unreleased allocation");
    check(stable,"inspection allocation grew");
    std::puts("PASS scene inspection");
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 2;
}
