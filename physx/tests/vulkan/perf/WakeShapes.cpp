// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include "RegressionAllocation.h"
#include "RegressionDevice.h"
#include <algorithm>
#include <atomic>
#include <vector>

using namespace physx;
namespace {
constexpr float dt=1.f/64.f;

struct Errors : PxDefaultErrorCallback
{
    std::atomic<bool> failed{false};
    void reportError(PxErrorCode::Enum code,const char* msg,const char* file,int line) override
    {
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        PxDefaultErrorCallback::reportError(code,msg,file,line);
    }
};

struct World
{
    PxScene* direct=nullptr;
    PxScene* mirror=nullptr;
    PxMaterial* mat=nullptr;
    PxRigidStatic* slab=nullptr;
    std::vector<PxRigidDynamic*> bodies;
    ~World()
    {
        for(auto*& body:bodies) PX_RELEASE(body);
        PX_RELEASE(slab);
        PX_RELEASE(mat);
        PX_RELEASE(direct);
        PX_RELEASE(mirror);
    }
    bool init(PxPhysics& sdk,PxVulkanContext& ctx,PxCpuDispatcher& cpu,bool tgs,bool withMirror)
    {
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.gravity=PxVec3(0.f);
        desc.cpuDispatcher=&cpu;
        desc.filterShader=PxDefaultSimulationFilterShader;
        desc.broadPhaseType=PxBroadPhaseType::eGPU;
        desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_PCM;
        if(withMirror) mirror=PxCreateVulkanScene(sdk,desc,ctx);
        desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API|PxSceneFlag::eDISABLE_SLEEPING;
        direct=PxCreateVulkanScene(sdk,desc,ctx);
        mat=sdk.createMaterial(.5f,.5f,0.f);
        return mat && direct && (!withMirror || mirror);
    }
};

bool step(PxScene& scene)
{
    PxU32 error=0;
    return scene.simulate(dt) && scene.fetchResults(true,&error) && !error;
}

bool wake(PxPhysics& sdk,PxVulkanContext& ctx,PxCpuDispatcher& cpu,bool tgs)
{
    World w;
    if(!w.init(sdk,ctx,cpu,tgs,true)) return false;
    auto* a=sdk.createRigidDynamic(PxTransform(PxIdentity));
    w.bodies.push_back(a);
    if(!a || !PxRigidActorExt::createExclusiveShape(*a,PxSphereGeometry(.25f),*w.mat)) return false;
    bool ok=true;
    for(unsigned pass=0;pass<2;pass++)
    {
        // Prime the SDK solver counter with a distinct, deterministic prior frame.
        if(!w.mirror->addActor(*a)) return false;
        a->setWakeCounter(.625f);
        if(!step(*w.mirror)) return false;
        const float prior=a->getWakeCounter();
        w.mirror->removeActor(*a);
        if(a->getScene() || !w.direct->addActor(*a)) return false;
        // Insertion into a sleep-disabled scene wakes the actor. Seed afterwards.
        const float seed=pass?1.125f:.875f;
        a->setWakeCounter(seed);
        if(!step(*w.direct) || !step(*w.direct)) return false;
        w.direct->removeActor(*a);
        if(a->getScene()) return false;
        // Only inspect SDK state once the actor is outside the Direct scene.
        const float detached=a->getWakeCounter();
        if(!w.mirror->addActor(*a)) return false;
        const float reattached=a->getWakeCounter();
        if(!step(*w.mirror)) return false;
        const float resumed=a->getWakeCounter();
        w.mirror->removeActor(*a);
        std::printf("WAKE pass=%u prior=%.9g seed=%.9g detached=%.9g reattached=%.9g resumed=%.9g\n",
                    pass,prior,seed,detached,reattached,resumed);
        if(prior!=.625f-dt || detached!=seed || reattached!=seed || resumed!=seed-dt) ok=false;
    }
    return ok;
}

PxVec3 start(unsigned i)
{
    return i?PxVec3(float(i%96)*4.f-190.f,0.f,float(i/96)*4.f-120.f):PxVec3(0.f,0.f,120.f);
}

unsigned shapeCount(unsigned i)
{
    return !i?259u:i%13==0?0u:i%4==0?3u:1u;
}

bool shapes(PxPhysics& sdk,PxVulkanContext& ctx,PxCpuDispatcher& cpu,bool tgs)
{
    World w;
    if(!w.init(sdk,ctx,cpu,tgs,false)) return false;
    PxScene& scene=*w.direct;
    w.slab=sdk.createRigidStatic(PxTransform(0.f,1.09375f,0.f));
    if(!w.slab || !PxRigidActorExt::createExclusiveShape(*w.slab,PxBoxGeometry(300.f,.03125f,300.f),*w.mat)
       || !scene.addActor(*w.slab)) return false;
    constexpr unsigned total=5121;
    w.bodies.resize(total);
    for(unsigned i=0;i<total;i++)
    {
        auto* a=w.bodies[i]=sdk.createRigidDynamic(PxTransform(start(i)));
        if(!a) return false;
        for(unsigned j=0;j<shapeCount(i);j++)
        {
            auto* shape=PxRigidActorExt::createExclusiveShape(*a,PxSphereGeometry(.125f),*w.mat);
            if(!shape) return false;
            shape->setLocalPose(PxTransform(0.f,0.f,float(j)*.5f));
        }
        a->setLinearDamping(0.f);
        a->setLinearVelocity(PxVec3(0.f,16.f,0.f));
        if(!scene.addActor(*a)) return false;
    }
    if(!step(scene)) return false;
    for(unsigned i=4;i<total;i+=5) scene.removeActor(*w.bodies[i]);
    // Every free-flight step moves 1/4 m. On step 4 the collision pass
    // still sees y=.75, then step 5 sees y=1 under the slab at y=1.0625.
    for(unsigned i=0;i<3;i++) if(!step(scene)) return false;
    std::vector<PxU32> ids,live;
    std::vector<PxU64> expected,observed;
    unsigned empty=0,multi=0;
    for(unsigned i=0;i<total;i++)
    {
        if(i%5==4) continue;
        auto* a=w.bodies[i];
        live.push_back(i);
        ids.push_back(a->getGPUIndex());
        const unsigned count=shapeCount(i);
        empty+=count==0;
        multi+=count>1;
        expected.insert(expected.end(),count,PxU64(size_t(a)));
    }
    auto sortedIds=ids;
    std::sort(sortedIds.begin(),sortedIds.end());
    std::printf("NODES live=%u first=%u last=%u empty=%u multi=%u expected=%u\n",
                unsigned(ids.size()),sortedIds.front(),sortedIds.back(),empty,multi,unsigned(expected.size()));
    if(sortedIds.back()==PX_MAX_U32 || sortedIds.back()-sortedIds.front()<ids.size() ||
       std::adjacent_find(sortedIds.begin(),sortedIds.end())!=sortedIds.end()) return false;
    RegressionAllocation indices,poses,contacts;
    const auto device=PxGetVulkanDevice(ctx);
    PxVulkanRigidRead r;
    r.count=PxU32(ids.size());
    r.indexBytes=sizeof(PxU32)*ids.size();
    r.dataBytes=sizeof(PxTransform)*ids.size();
    r.offsets[PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE]=0;
    PxVulkanContactRead c;
    c.dataBytes=16+256*expected.size();
    if(!indices.init(device,r.indexBytes,true) || !poses.init(device,r.dataBytes,true,true) ||
       !contacts.init(device,c.dataBytes,true,true)) return false;
    r.indices=indices.buffer;
    r.data=poses.buffer;
    c.data=contacts.buffer;
    std::memcpy(indices.mapped,ids.data(),size_t(r.indexBytes));
    if(!PxGetVulkanRigidDynamicData(scene,ctx,r)) return false;
    const auto* data=static_cast<const PxTransform*>(poses.mapped);
    for(unsigned j=0;j<live.size();j++)
    {
        const PxVec3 target=start(live[j])+PxVec3(0.f,1.f,0.f);
        if(!data[j].isValid() || data[j].p!=target)
        {
            std::printf("POSE index=%u actor=%u y=%.9g\n",ids[j],live[j],data[j].p.y);
            return false;
        }
    }
    const auto* h=static_cast<const PxVulkanContactHeader*>(contacts.mapped);
    if(!PxCopyVulkanContactData(scene,ctx,c) || h->status || h->pairCount) return false;
    if(!step(scene) || !PxCopyVulkanContactData(scene,ctx,c)) return false;
    std::printf("CONTACTS pairs=%u bytes=%u status=%u\n",h->pairCount,h->requiredBytes,h->status);
    if(h->status || h->pairCount!=expected.size() || h->requiredBytes!=16+208*expected.size()) return false;
    const auto* pairs=reinterpret_cast<const PxVulkanContactPair*>(h+1);
    std::vector<PxU32> refs;
    for(unsigned j=0;j<h->pairCount;j++)
    {
        const auto& p=pairs[j];
        if(p.nbContacts!=1 || p.nbPatches!=1 || p.actor1!=PxU64(size_t(w.slab))) return false;
        observed.push_back(p.actor0);
        refs.push_back(p.transformCacheRef0);
    }
    std::sort(refs.begin(),refs.end());
    std::sort(observed.begin(),observed.end());
    std::sort(expected.begin(),expected.end());
    return std::adjacent_find(refs.begin(),refs.end())==refs.end() && observed==expected;
}
}

int main(int argc,char** argv)
{
    if(!regressionDevice::parse(argc,argv,2) || (std::strcmp(argv[1],"pgs") && std::strcmp(argv[1],"tgs")))
    {
        std::fprintf(stderr,"Usage: WakeShapes pgs|tgs [--device index]\n");
        return 2;
    }
    const bool tgs=!std::strcmp(argv[1],"tgs");
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    const bool wakeOK=sdk && cpu && ctx && wake(*sdk,*ctx,*cpu,tgs);
    const bool shapesOK=sdk && cpu && ctx && shapes(*sdk,*ctx,*cpu,tgs);
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    foundation->release();
    std::printf("RESULT solver=%s wake=%d shapes=%d sdkErrors=%d\n",argv[1],int(wakeOK),int(shapesOK),int(errors.failed.load()));
    return wakeOK && shapesOK && !errors.failed?0:1;
}
