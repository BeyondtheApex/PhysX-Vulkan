// SPDX-License-Identifier: Apache-2.0
// Race independent scene lifetimes against registration and final release
// of unrelated materials. No scene, actor or material is edited by two threads.
#include <PxPhysicsAPI.h>
#include "RegressionDevice.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace {
using namespace physx;

struct Errors final : PxErrorCallback {
    std::atomic_bool failed{false};
    void reportError(PxErrorCode::Enum code,const char* text,const char*,int) override {
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        std::fprintf(stderr,"%s\n",text);
    }
} errors;
struct Allocator final : PxAllocatorCallback {
    PxDefaultAllocator base;
    std::atomic_size_t live{0};
    void* allocate(size_t bytes,const char* name,const char* source,int line) override {
        void* p=base.allocate(bytes,name,source,line);
        if(p) ++live;
        return p;
    }
    void deallocate(void* p) override {
        if(p) { --live; base.deallocate(p); }
    }
} allocations;
void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }

// A failed participant must release every peer, including on SDK errors.
struct Rendezvous {
    std::mutex mutex;
    std::condition_variable cv;
    unsigned waiting=0,generation=0;
    bool cancelled=false;
    void join() {
        std::unique_lock<std::mutex> guard(mutex);
        const auto current=generation;
        if(++waiting==3) { waiting=0; ++generation; cv.notify_all(); }
        else cv.wait(guard,[&]{return cancelled || generation!=current;});
        check(!cancelled,"peer cancelled");
    }
    void cancel() {
        std::lock_guard<std::mutex> guard(mutex);
        cancelled=true;
        cv.notify_all();
    }
};
struct Watchdog {
    std::mutex mutex;
    std::condition_variable cv;
    bool complete=false;
    std::thread worker;
    Watchdog() : worker([this]{
        std::unique_lock<std::mutex> guard(mutex);
        if(!cv.wait_for(guard,std::chrono::seconds(180),[this]{return complete;})) {
            std::fprintf(stderr,"Scene/material test timed out after 180 seconds\n");
            std::fflush(stderr);
            std::_Exit(124);
        }
    }) {}
    ~Watchdog() {
        { std::lock_guard<std::mutex> guard(mutex); complete=true; }
        cv.notify_one();
        worker.join();
    }
};
struct Host {
    PxFoundation* foundation=nullptr;
    PxPhysics* sdk=nullptr;
    PxVulkanContext* context=nullptr;
    PxDefaultCpuDispatcher* cpu=nullptr;
    void open() {
        foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocations,errors);
        check(foundation,"foundation");
        sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
        context=PxCreateVulkanContext(*foundation,regressionDevice::config);
        cpu=PxDefaultCpuDispatcherCreate(2);
        check(sdk && context && cpu,"startup");
        regressionDevice::report(*context);
        PxSetVulkanComputeStatisticsEnabled(*context,true);
    }
    ~Host() { PX_RELEASE(cpu); PX_RELEASE(sdk); PX_RELEASE(context); PX_RELEASE(foundation); }
};

struct World {
    PxMaterial* mat[2]={};
    PxScene* scene=nullptr;
    PxRigidStatic* floor[2]={};
    PxRigidDynamic* actor[2]={};
    unsigned elastic=0;
    void prepare(Host& host,unsigned phase) {
        elastic=phase&1u;
        // The first material must be in the initial registry snapshot.
        mat[0]=host.sdk->createMaterial(.4f,.3f,elastic==0 ? .9f : 0.f);
        check(mat[0],"initial material");
    }
    void create(Host& host,unsigned worker) {
        PxSceneDesc desc(host.sdk->getTolerancesScale());
        desc.cpuDispatcher=host.cpu;
        desc.filterShader=PxDefaultSimulationFilterShader;
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_PCM;
        desc.broadPhaseType=PxBroadPhaseType::eGPU;
        desc.solverType=worker ? PxSolverType::eTGS : PxSolverType::ePGS;
        desc.gravity=PxVec3(0.f);
        desc.bounceThresholdVelocity=.5f;
        scene=PxCreateVulkanScene(*host.sdk,desc,*host.context);
        check(scene && PxGetVulkanSceneContext(*scene)==host.context,"scene create");
        // The second registration must reach an already published scene.
        mat[1]=host.sdk->createMaterial(.4f,.3f,elastic==1 ? .9f : 0.f);
        check(mat[1],"late material");
        for(unsigned i=0;i<2;++i) {
            const float x=3.f*float(i);
            floor[i]=host.sdk->createRigidStatic(PxTransform(x,-.5f,0.f));
            actor[i]=host.sdk->createRigidDynamic(PxTransform(x,.499f,0.f));
            check(floor[i] && actor[i] &&
                  PxRigidActorExt::createExclusiveShape(*floor[i],PxBoxGeometry(1.f,.5f,1.f),*mat[i]) &&
                  PxRigidActorExt::createExclusiveShape(*actor[i],PxSphereGeometry(.5f),*mat[i]),"shapes");
            actor[i]->setLinearDamping(0.f);
            actor[i]->setLinearVelocity(PxVec3(0.f,-8.f,0.f));
            check(scene->addActor(*floor[i]) && scene->addActor(*actor[i]),"insertion");
            PX_RELEASE(mat[i]); // only the two shapes retain this material
        }
    }
    void step() {
        PxU32 code=0;
        check(scene->simulate(1.f/120.f) && scene->fetchResults(true,&code) && !code,"first step");
        // Both bodies must be supported on the first step. Restitution
        // alternates across cycles so a stale material slot cannot pass.
        const float high=actor[elastic]->getLinearVelocity().y;
        const float low=actor[1-elastic]->getLinearVelocity().y;
        if(!(std::isfinite(high) && std::isfinite(low) && high>4.f && high<10.f && std::abs(low)<1.f)) {
            std::fprintf(stderr,"unexpected first step elastic=%u high=%g low=%g\n",elastic,double(high),double(low));
            throw std::runtime_error("material response");
        }
    }
    void close() {
        for(auto& a:actor) PX_RELEASE(a);
        for(auto& f:floor) PX_RELEASE(f);
        for(auto& m:mat) PX_RELEASE(m);
        PX_RELEASE(scene);
    }
    ~World() { close(); }
};

void run(Host& host,unsigned cycles) {
    constexpr unsigned burst=32;
    const PxU32 materials=host.sdk->getNbMaterials();
    check(host.sdk->getNbScenes()==0,"unexpected initial scenes");
    Rendezvous gate;
    std::atomic_uint active[3];
    for(auto& counter:active) counter.store(0);
    unsigned overlapping[3]={};
    std::thread thread[3];
    std::atomic_bool failed{false};
    auto participant=[&](unsigned id) {
        try {
            for(unsigned cycle=0;cycle<cycles;++cycle) {
                World world;
                if(id<2) world.prepare(host,id+cycle);
                // On alternating cycles, start the TGS scene one phase
                // early. Its material sync now races PGS setup and its
                // final release overlaps the other scene's first step.
                const bool stagger=(cycle&1u)!=0;
                if(stagger && id==1) world.create(host,id);
                for(unsigned phase=0;phase<3;++phase) {
                    gate.join();
                    if(id<2) {
                        const unsigned op=phase+unsigned(stagger && id==1);
                        if(op<3) {
                            ++active[op];
                            if(op==0) world.create(host,id);
                            if(op==1) world.step();
                            if(op==2) world.close();
                            --active[op];
                        }
                    } else {
                        for(unsigned i=0;i<burst;++i) {
                            const unsigned before[]={active[0].load(),active[1].load(),active[2].load()};
                            PxMaterial* m=host.sdk->createMaterial(.6f,.4f,float(i%5)*.2f);
                            check(m,"concurrent registration");
                            m->release();
                            for(unsigned op=0;op<3;++op)
                                if(before[op] && active[op].load()) ++overlapping[op];
                            std::this_thread::yield();
                        }
                    }
                    gate.join();
                    if(id==2) {
                        const unsigned expected=phase==2 ? 0u : (phase==1 && stagger ? 1u : 2u);
                        check(host.sdk->getNbScenes()==expected,"scene registry count");
                        check(host.sdk->getNbMaterials()==materials+2u*expected,"material registry count");
                    }
                    gate.join();
                }
            }
        } catch(const std::exception& e) {
            std::fprintf(stderr,"worker %u failed: %s\n",id,e.what());
            failed=true;
            gate.cancel();
        }
    };
    try { for(unsigned i=0;i<3;++i) thread[i]=std::thread(participant,i); }
    catch(...) { failed=true; gate.cancel(); }
    for(auto& t:thread) if(t.joinable()) t.join();
    check(!failed && !errors.failed,"worker or SDK failure");
    const auto s=PxGetVulkanComputeStatistics(*host.context);
    check(!s.deviceBytes && !s.mappedBytes,"live scene buffers");
    std::printf("REGISTRY scenes=%u first_steps=%u churn=%u overlap_create=%u overlap_step=%u overlap_close=%u\n",
                cycles*2,cycles*2,cycles*3*burst,overlapping[0],overlapping[1],overlapping[2]);
}
}

int main(int argc,char** argv) try {
    Watchdog deadline;
    if(!regressionDevice::parse(argc,argv,3)) return 2;
    const bool checked=!std::strcmp(argv[1],"check");
    if(!checked && std::strcmp(argv[1],"run")) return 2;
    unsigned cycles=0;
    const char* end=argv[2]+std::strlen(argv[2]);
    const auto count=std::from_chars(argv[2],end,cycles);
    if(count.ec!=std::errc{} || count.ptr!=end || !cycles || cycles>32) return 2;
    regressionDevice::config.enableValidation=checked;
    {
        Host host;
        host.open();
        run(host,cycles);
    }
    check(!errors.failed && !allocations.live.load(),"SDK teardown");
    std::puts("PASS independent Vulkan scene and material lifetimes");
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 1;
}
