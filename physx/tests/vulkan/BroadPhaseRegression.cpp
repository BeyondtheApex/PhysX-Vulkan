// SPDX-License-Identifier: Apache-2.0
#include "PxPhysicsAPI.h"
#include "extensions/PxDefaultAllocator.h"
#include "task/PxCpuDispatcher.h"
#ifdef TEST_CUDA
#include "gpu/PxGpu.h"
#else
#include "PxVulkanContext.h"
#endif
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>
#include <utility>
#include <cstdint>

using namespace physx;

struct Errors : PxErrorCallback
{
    std::atomic<int> failures{0};
    const char* expectedError=nullptr;
    void reportError(PxErrorCode::Enum code, const char* message, const char* file, int line) override
    {
        if(expectedError && code==PxErrorCode::eINVALID_OPERATION && std::strstr(message,expectedError))
        {
            expectedError=nullptr;
            return;
        }
        std::fprintf(stderr, "PhysX %d %s:%d %s\n", int(code),file,line,message);
        if(code != PxErrorCode::eDEBUG_INFO && code != PxErrorCode::ePERF_WARNING) ++failures;
    }
};

using Pair = std::pair<PxU32,PxU32>;
using Pairs = std::vector<Pair>;
static size_t referenceDuplicates=0;
struct Item
{
    bool active = false;
    PxBounds3 bounds = PxBounds3::empty();
    PxU32 group = PX_INVALID_BP_FILTER_GROUP;
    float distance = 0;
};

// Independent scalar oracle used only by this executable.
static uint32_t key(float f)
{
    uint32_t u;
    std::memcpy(&u,&f,4);
    return (u & 0x80000000u ? ~u : u ^ 0x80000000u) >> 5;
}

static bool overlap(const Item& a, const Item& b)
{
    if(!a.active || !b.active || a.group==b.group) return false;
    for(int k=0;k<3;++k)
        if(key(a.bounds.maximum[k]+a.distance)<key(b.bounds.minimum[k]-b.distance) ||
           key(b.bounds.maximum[k]+b.distance)<key(a.bounds.minimum[k]-a.distance)) return false;
    return true;
}

static bool compare(FILE* trace, unsigned frame, char event, const Pairs& expected,
                    const PxBroadPhasePair* data, PxU32 count)
{
    Pairs actual;
    for(PxU32 i=0;i<count;++i)
        actual.emplace_back(std::min(data[i].mID0,data[i].mID1),std::max(data[i].mID0,data[i].mID1));
    std::sort(actual.begin(),actual.end());
    std::fprintf(trace,"%u %c %u\n",frame,event,count);
    for(auto pair : actual) std::fprintf(trace,"%u %u\n",pair.first,pair.second);
#ifdef TEST_CUDA
    // The SDK scene calls PxgAABBManager::processFoundPairs/processLostPairs
    // to purge duplicates. The standalone CUDA path returns the pre-purge data.
    auto end=std::unique(actual.begin(),actual.end());
    referenceDuplicates+=size_t(actual.end()-end);
    actual.erase(end,actual.end());
#endif
    if(actual==expected) return true;
    std::fprintf(stderr,"frame %u %c expected %zu pairs, received %u\n",frame,event,expected.size(),count);
    size_t i=0;
    while(i<actual.size() && i<expected.size() && actual[i]==expected[i]) ++i;
    if(i<actual.size()) std::fprintf(stderr,"actual[%zu] = %u,%u\n",i,actual[i].first,actual[i].second);
    if(i<expected.size()) std::fprintf(stderr,"expected[%zu] = %u,%u\n",i,expected[i].first,expected[i].second);
    return false;
}

static bool replay(PxAABBManager& manager,FILE* trace)
{
    constexpr unsigned n=257;
    std::vector<Item> prev(n), curr(n);
    unsigned seed=12345;
    auto random = [&]() { seed = 1664525u*seed + 1013904223u; return seed; };
    auto add = [&](unsigned id, float x, float y, float z, PxU32 group, float d=0.0f)
    {
        PxVec3 p(x,y,z);
        curr[id] = {true,PxBounds3(p,p+PxVec3(1.0f)),group,d};
        manager.addObject(id,curr[id].bounds,group,d);
    };
    auto move = [&](unsigned id, float x,float y,float z,float d=0.0f)
    {
        PxVec3 p(x,y,z);
        curr[id].bounds = PxBounds3(p,p+PxVec3(1.0f));
        curr[id].distance = d;
        manager.updateObject(id,&curr[id].bounds,&curr[id].distance);
    };
    auto remove = [&](unsigned id) { curr[id].active=false; manager.removeObject(id); };
    size_t totalCreated=0,totalDeleted=0;
    for(unsigned frame=0;frame<120;++frame)
    {
        switch(frame)
        {
        case 0:
            add(0,0,0,0,PxGetBroadPhaseStaticFilterGroup());
            add(1,1,0,0,PxGetBroadPhaseDynamicFilterGroup(1));
            add(2,1,0,0,PxGetBroadPhaseDynamicFilterGroup(1));
            add(3,0,0,0,PxGetBroadPhaseStaticFilterGroup());
            break;
        case 1: move(1,3,0,0); break;
        case 2: move(1,1.25f,0,0,0.25f); break;
        case 3: remove(2); break;
        case 4: add(2,0.125f,0,0,PxGetBroadPhaseKinematicFilterGroup(3)); break;
        case 5: break;
        case 6: add(256,0,0,0,PxGetBroadPhaseDynamicFilterGroup(17)); break;
        case 7: move(256,30,0,0); move(2,31,0,0); break;
        case 8:
            for(unsigned i=4;i<256;++i) add(i,0,0,0,PxGetBroadPhaseDynamicFilterGroup(i));
            break;
        case 9:
            for(unsigned i=0;i<n;++i) move(i,float(i)*3.0f,0,0);
            break;
        default:
            for(unsigned i=0;i<n;++i)
            {
                const unsigned op=random()%64;
                if(op>24) continue;
                if(curr[i].active && op==0) { remove(i); continue; }
                const float x=float(int(random()%65)-32)*0.125f;
                const float y=float(int(random()%63)-31)*0.125f;
                const float z=float(int(random()%61)-30)*0.125f;
                const float d=float(random()%3)*0.0625f;
                if(curr[i].active) move(i,x,y,z,d);
                else add(i,x,y,z,PxGetBroadPhaseDynamicFilterGroup(i%45),d);
            }
        }
        PxBroadPhaseResults r;
        manager.updateAndFetchResults(r);
        Pairs added,lost;
        for(unsigned i=0;i<n;++i)
            for(unsigned j=i+1;j<n;++j)
            {
                if(!curr[i].active || !curr[j].active) continue;
                bool before=overlap(prev[i],prev[j]), after=overlap(curr[i],curr[j]);
                if(before!=after) (after ? added : lost).emplace_back(i,j);
            }
        if(!compare(trace,frame,'+',added,r.mCreatedPairs,r.mNbCreatedPairs) ||
           !compare(trace,frame,'-',lost,r.mDeletedPairs,r.mNbDeletedPairs)) return false;
        totalCreated+=added.size();
        totalDeleted+=lost.size();
        prev=curr;
    }
    std::printf("120 frames, %zu created, %zu lost, exact set match, %zu CUDA duplicates\n",
                totalCreated,totalDeleted,referenceDuplicates);
    return true;
}

struct Dispatcher : PxCpuDispatcher
{
    void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
    uint32_t getWorkerCount() const override { return 0; }
};

static PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                            PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return PxFilterFlag::eDEFAULT;
}

#ifdef TEST_CUDA
using DeviceContext=PxCudaContextManager;
#else
using DeviceContext=PxVulkanContext;
#endif

// Deliberately exercise the SDK's independent GPU broadphase setting. Dynamics
// are left at the stock CPU setting on BOTH sides of this specific comparison.
static bool testScene(PxPhysics& physics, DeviceContext& context, bool packIDs)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.gravity=PxVec3(0,-9.81f,0);
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=filter;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    PxGpuBroadPhaseDesc bpConfig;
    if(packIDs) bpConfig.gpuBroadPhaseNbBitsEnvIDX=3;
    desc.gpuBroadPhaseDesc=&bpConfig;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    PxScene* scene=physics.createScene(desc);
#else
    PxScene* scene=PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene || scene->getBroadPhaseType()!=PxBroadPhaseType::eGPU) return false;
    PxMaterial* material=physics.createMaterial(0.5f,0.5f,0.0f);
    auto* ground=physics.createRigidStatic(PxTransform(PxVec3(0,-0.5f,0)));
    auto* slab=physics.createShape(PxBoxGeometry(10,0.5f,10),*material);
    ground->attachShape(*slab);
    slab->release();
    scene->addActor(*ground);
    auto* shape=physics.createShape(PxSphereGeometry(0.5f),*material);
    PxRigidDynamic* bodies[2]={};
    bool ok=true;
    for(unsigned i=0;i<2;++i)
    {
        auto* body=physics.createRigidDynamic(PxTransform(PxVec3(0,3,0)));
        ok &= body->setEnvironmentID(i+1);
        ok &= body->attachShape(*shape);
        ok &= scene->addActor(*body);
        bodies[i]=body;
    }
    shape->release();
    for(unsigned frame=0;frame<150 && ok;++frame)
    {
        scene->simulate(1.0f/60.0f);
        ok &= scene->fetchResults(true);
        const PxVec3 a=bodies[0]->getGlobalPose().p, b=bodies[1]->getGlobalPose().p;
        if(!a.isFinite() || !b.isFinite() || (a-b).magnitude()>0.0001f || a.y < 0.35f) ok=false;
    }
    const float height=bodies[0]->getGlobalPose().p.y;
    ok &= height>0.48f && height<0.52f;
    std::printf("PxScene GPU broadphase, packed=%d, height=%.8f: %s\n",
                int(packIDs),double(height),ok ? "PASS" : "FAIL");
    for(auto* body:bodies) body->release();
    ground->release();
    material->release();
    scene->release();
    return ok;
}

#ifndef TEST_CUDA
static bool testRollback(PxVulkanContext& context, Errors& errors)
{
    PxBroadPhaseDesc desc(PxBroadPhaseType::eGPU);
    desc.mFoundLostPairsCapacity=1;
    PxBroadPhase* bp=PxCreateBroadPhase(desc,context);
    if(!bp) return false;
    PxBounds3 boxes[3];
    PxU32 ids[]={0,1,2};
    PxU32 groups[3];
    for(unsigned i=0;i<3;++i)
    {
        boxes[i]=PxBounds3(PxVec3(0),PxVec3(1));
        groups[i]=PxGetBroadPhaseDynamicFilterGroup(i);
    }
    PxBroadPhaseResults r;
    auto insert = [&](unsigned count) {
        bp->updateAndFetchResults(r,PxBroadPhaseUpdateData(ids,count,nullptr,0,nullptr,0,boxes,groups,nullptr,3));
    };
    errors.expectedError="rolled back";
    insert(3);
    bool ok=!errors.expectedError && !r.mNbCreatedPairs && !r.mNbDeletedPairs;
    insert(2);
    ok=ok && r.mNbCreatedPairs==1 && !r.mNbDeletedPairs &&
       r.mCreatedPairs[0].mID0==0 && r.mCreatedPairs[0].mID1==1;
    bp->release();
    return ok;
}

static bool testNoFallback(PxPhysics& physics,Errors& errors)
{
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    errors.expectedError="Refusing CPU substitution";
    PxScene* scene=physics.createScene(desc);
    if(scene) scene->release();
    return !scene && !errors.expectedError;
}

static bool testSceneOverflow(PxPhysics& physics,Errors& errors)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=filter;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.gpuDynamicsConfig.foundLostPairsCapacity=1;
    // Exercise the unmodified scene factory and its implicit hardware selection.
    PxScene* scene=physics.createScene(desc);
    if(!scene || scene->getBroadPhaseType()!=PxBroadPhaseType::eGPU) return false;
    auto* material=physics.createMaterial(0.5f,0.5f,0.0f);
    auto* shape=physics.createShape(PxSphereGeometry(0.5f),*material);
    PxRigidDynamic* bodies[3]={};
    for(auto& body:bodies)
    {
        body=physics.createRigidDynamic(PxTransform(PxIdentity));
        body->attachShape(*shape);
        scene->addActor(*body);
    }
    shape->release();
    PxU32 errorState=0;
    errors.expectedError="rolled back";
    bool ok=scene->simulate(1.0f/60.0f) && scene->fetchResults(true,&errorState);
    ok &= !errors.expectedError && errorState!=0;
    for(auto* body:bodies) body->release();
    material->release();
    scene->release();
    return ok;
}
#endif

int main(int argc,char** argv)
{
    if(argc!=2) return 2;
#ifdef _MSC_VER
    FILE* trace=nullptr;
    if(fopen_s(&trace,argv[1],"wb")!=0) return 3;
#else
    FILE* trace=std::fopen(argv[1],"wb");
#endif
    if(!trace) return 3;
    PxDefaultAllocator allocator;
    Errors errors;
    PxFoundation* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 4;
    PxPhysics* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    if(!physics) return 5;
    PxBroadPhaseDesc desc(PxBroadPhaseType::eGPU);
    desc.mContextID=123;
#ifdef TEST_CUDA
#ifdef _WIN32
    struct LocalGpuModule : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } gpuModule;
    PxSetPhysXGpuLoadHook(&gpuModule);
#endif
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    if(!context || !context->contextIsValid()) return 6;
    desc.mContextManager=context;
    auto* bp=PxCreateBroadPhase(desc);
    std::puts("CUDA reference");
#else
    PxVulkanContextDesc config;
    config.enableValidation=true;
    auto* context=PxCreateVulkanContext(*foundation,config);
    if(!context) return 6;
    auto* bp=PxCreateBroadPhase(desc,*context);
    std::printf("Vulkan %s\n",context->getDeviceName());
#endif
    if(!bp || bp->getType()!=PxBroadPhaseType::eGPU || bp->getContextID()!=123) return 7;
    auto* manager=PxCreateAABBManager(*bp);
    if(!manager) return 8;
    bool ok=replay(*manager,trace);
    manager->release();
    ok &= testScene(*physics,*context,false);
    ok &= testScene(*physics,*context,true);
#ifndef TEST_CUDA
    if(!testRollback(*context,errors)) { std::puts("rollback failed"); ok=false; }
    if(!testNoFallback(*physics,errors)) { std::puts("CPU substitution guard failed"); ok=false; }
    if(!testSceneOverflow(*physics,errors)) { std::puts("scene overflow guard failed"); ok=false; }
    // A live broadphase holds a strong context reference.
    context->release();
    bp->release();
#else
    bp->release();
    context->release();
#endif
    physics->release();
    foundation->release();
    if(std::fclose(trace)!=0) return 9;
    return ok && !errors.failures ? 0 : 10;
}
