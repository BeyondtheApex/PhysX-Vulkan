// SPDX-License-Identifier: Apache-2.0
// Build explicitly via Build.ps1 -Client MixedCcd. Vulkan only.
// Named CCD flags and geometry mirror CcdClient and DirectCcdClient.
#include <PxPhysicsAPI.h>
#include "NpSceneAccessor.h"
#include "RegressionDevice.h"
#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>
using namespace physx;
namespace {
constexpr PxU32 rigid=513, trees=67, rest=257, shots=rigid+trees;
constexpr float dt=1.f/64.f;
using Keys=std::vector<size_t>;
struct Errors : PxDefaultErrorCallback
{
    std::atomic<bool> failed{false};
    void reportError(PxErrorCode::Enum code,const char* text,const char* file,int line) override
    {
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        std::fprintf(stderr,"SDK code=%d %s(%d) %s\n",int(code),file?file:"?",line,text?text:"?");
    }
};
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eSOLVE_CONTACT|PxPairFlag::eDETECT_DISCRETE_CONTACT;
    if(a.word0 || b.word0)
        flags|=PxPairFlag::eDETECT_CCD_CONTACT|PxPairFlag::eNOTIFY_TOUCH_CCD|PxPairFlag::eNOTIFY_TOUCH_FOUND;
    return PxFilterFlag::eDEFAULT;
}
struct World : PxSimulationEventCallback
{
    PxScene* scene=nullptr;
    PxMaterial* mat=nullptr;
    PxRigidStatic* wall=nullptr;
    PxRigidStatic* floorBody=nullptr;
    PxRigidDynamic* bullets[rigid]={};
    PxRigidDynamic* resting[rest]={};
    PxArticulationReducedCoordinate* links[trees]={};
    PxArticulationLink* tips[trees]={};
    Keys hits,found;
    std::mutex lock;
    bool ok=true;
    ~World()
    {
        PX_RELEASE(scene);
        for(auto*& a:links) PX_RELEASE(a);
        for(auto*& a:bullets) PX_RELEASE(a);
        for(auto*& a:resting) PX_RELEASE(a);
        PX_RELEASE(wall);
        PX_RELEASE(floorBody);
        PX_RELEASE(mat);
    }
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,const PxU32) override {}
    void onContact(const PxContactPairHeader& h,const PxContactPair* pairs,PxU32 n) override
    {
        std::lock_guard<std::mutex> guard(lock);
        const bool first=h.actors[0]==wall;
        if(!first && h.actors[1]!=wall) { ok=false; return; }
        const auto key=size_t(h.actors[first?1:0]);
        for(PxU32 i=0;i<n;++i)
        {
            if(pairs[i].events&PxPairFlag::eNOTIFY_TOUCH_CCD) hits.push_back(key);
            if(pairs[i].events&PxPairFlag::eNOTIFY_TOUCH_FOUND) found.push_back(key);
        }
    }
    PxRigidBody* body(PxU32 i) const
    {
        if(i<rigid) return bullets[i];
        return tips[i-rigid];
    }
};
PxVec3 lane(PxU32 i)
{
    return PxVec3(-2.f,float(i/32)*2.f,float(i%32)*2.f);
}
bool run(PxPhysics& sdk,PxVulkanContext& ctx,PxCpuDispatcher& cpu,bool tgs)
{
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.gravity=PxVec3(0.f,-8.f,0.f);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_PCM|PxSceneFlag::eENABLE_CCD|
                PxSceneFlag::eENABLE_ACTIVE_ACTORS|PxSceneFlag::eENABLE_STABILIZATION;
    desc.ccdMaxPasses=1;
    desc.filterShader=filter;
    desc.simulationEventCallback=&w;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.mat=sdk.createMaterial(0.f,0.f,0.f);
    w.wall=sdk.createRigidStatic(PxTransform(0.f,18.f,31.f));
    w.floorBody=sdk.createRigidStatic(PxTransform(-12.f,-6.25f,16.f));
    if(!w.scene || !w.mat || !w.wall || !w.floorBody) return false;
    // Private, version-matched diagnostic interface. Read only after fetchResults.
    auto& access=static_cast<NpSceneAccessor&>(*w.scene);
    access.setFrozenActorFlag(true);
    auto* slab=PxRigidActorExt::createExclusiveShape(*w.wall,PxBoxGeometry(.0625f,21.f,34.f),*w.mat);
    if(!slab || !PxRigidActorExt::createExclusiveShape(*w.floorBody,PxBoxGeometry(10.f,.125f,18.f),*w.mat)) return false;
    slab->setSimulationFilterData(PxFilterData(1,0,0,0));
    if(!w.scene->addActor(*w.wall) || !w.scene->addActor(*w.floorBody)) return false;
    auto arm=[&](PxRigidBody& b) {
        b.setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);
        b.setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD,true);
        b.setLinearDamping(0.f);
        return PxRigidActorExt::createExclusiveShape(b,PxSphereGeometry(.125f),*w.mat)!=nullptr;
    };
    Keys expected,stable;
    for(PxU32 i=0;i<rigid;++i)
    {
        auto* b=w.bullets[i]=sdk.createRigidDynamic(PxTransform(lane(i)));
        if(!b || !arm(*b)) return false;
        b->setWakeCounter(100.f);
        if(!w.scene->addActor(*b)) return false;
    }
    for(PxU32 i=0;i<trees;++i)
    {
        auto* a=w.links[i]=sdk.createArticulationReducedCoordinate();
        if(!a) return false;
        a->setArticulationFlag(PxArticulationFlag::eFIX_BASE,true);
        const PxVec3 p=lane(rigid+i);
        auto* root=a->createLink(nullptr,PxTransform(p-PxVec3(0,0,1)));
        auto* tip=w.tips[i]=root?a->createLink(root,PxTransform(p)):nullptr;
        if(!tip || !arm(*tip) || !tip->getInboundJoint()) return false;
        // ScBodyCore initializes links to 100*scale.length. A joint's
        // own velocity limit does not raise the link speed limit.
        if(!i) std::printf("LINK defaultMax=%.8g ",tip->getMaxLinearVelocity());
        tip->setMaxLinearVelocity(512.f);
        if(!i) std::printf("testMax=%.8g\n",tip->getMaxLinearVelocity());
        if(tip->getMaxLinearVelocity()<384.f) return false;
        auto* joint=tip->getInboundJoint();
        joint->setJointType(PxArticulationJointType::ePRISMATIC);
        joint->setMotion(PxArticulationAxis::eX,PxArticulationMotion::eFREE);
        joint->setParentPose(PxTransform(0,0,1));
        joint->setMaxJointVelocity(PxArticulationAxis::eX,512.f);
        if(!w.scene->addArticulation(*a)) return false;
        a->setWakeCounter(100.f);
    }
    for(PxU32 i=0;i<shots;++i) expected.push_back(size_t(static_cast<PxActor*>(w.body(i))));
    for(PxU32 i=0;i<rest;++i)
    {
        auto* b=w.resting[i]=sdk.createRigidDynamic(PxTransform(-20.f+float(i%16),-6.f,2.f*float(i/16)));
        if(!b || !PxRigidActorExt::createExclusiveShape(*b,PxSphereGeometry(.125f),*w.mat)) return false;
        b->setStabilizationThreshold(.25f);
        b->setWakeCounter(100.f);
        if(!w.scene->addActor(*b)) return false;
        stable.push_back(size_t(static_cast<PxActor*>(b)));
    }
    std::sort(expected.begin(),expected.end());
    std::sort(stable.begin(),stable.end());
    PxU32 launch=0;
    for(PxU32 frame=0;frame<144;++frame)
    {
        if(frame==launch && launch)
        {
            for(auto* b:w.bullets) b->setLinearVelocity(PxVec3(384,0,0));
            for(PxU32 i=0;i<trees;++i)
            {
                w.tips[i]->getInboundJoint()->setJointVelocity(PxArticulationAxis::eX,384.f);
                w.links[i]->updateKinematic(PxArticulationKinematicFlag::eVELOCITY);
            }
            for(auto* b:w.resting) b->setLinearVelocity(PxVec3(0,8,0));
        }
        w.found.clear();
        w.hits.clear();
        PxU32 status=0;
        if(!w.scene->simulate(dt) || !w.scene->fetchResults(true,&status) || status || !w.ok) return false;
        PxU32 n=0;
        auto** list=access.getFrozenActors(n);
        if(n && !list) return false;
        Keys frozen;
        for(PxU32 i=0;i<n;++i) frozen.push_back(size_t(list[i]));
        std::sort(frozen.begin(),frozen.end());
        if(!launch)
        {
            if(n || !(frame%32)) std::printf("SETTLE frame=%u frozen=%u\n",frame,n);
            if(!w.hits.empty() || !w.found.empty()) return false;
            if(!n) continue;
            if(frozen!=stable) return false;
            launch=frame+1;
            continue;
        }
        std::sort(w.found.begin(),w.found.end());
        std::sort(w.hits.begin(),w.hits.end());
        PxU32 badR=0,badL=0,badF=0,hitR=0,hitL=0;
        for(PxU32 i=0;i<shots;++i)
        {
            auto* b=w.body(i);
            const auto p=b->getGlobalPose();
            if(!p.isFinite() || !b->getLinearVelocity().isFinite() || p.p.x>=0.f || p.p.x<=-2.f)
                ++(i<rigid?badR:badL);
            if(std::binary_search(w.hits.begin(),w.hits.end(),size_t(static_cast<PxActor*>(b)))) ++(i<rigid?hitR:hitL);
        }
        for(auto* b:w.resting)
        {
            const auto p=b->getGlobalPose();
            PxRaycastBuffer ray;
            if(b->isSleeping() || !p.isFinite() || p.p.y<=-5.95f ||
               !w.scene->raycast(p.p+PxVec3(0,.5f,0),PxVec3(0,-1,0),.48f,ray) ||
               !ray.hasBlock || ray.block.actor!=b || PxAbs(ray.block.distance-.375f)>1e-4f) ++badF;
        }
        std::printf("SWEEP frame=%u frozen=%u found=%zu ccd=%zu hitRigid=%u hitLinks=%u badRigid=%u badLinks=%u badThaw=%u x=%.8g tipX=%.8g\n",
            frame,n,w.found.size(),w.hits.size(),hitR,hitL,badR,badL,badF,w.bullets[0]->getGlobalPose().p.x,w.tips[0]->getGlobalPose().p.x);
        return !n && !badR && !badL && !badF && w.found==expected && w.hits==expected;
    }
    std::fprintf(stderr,"No complete freeze/thaw cycle\n");
    return false;
}
}
int main(int argc,char** argv)
{
    if(argc>3 && !std::strcmp(argv[argc-1],"--validation"))
    {
        regressionDevice::config.enableValidation=true;
        --argc;
    }
    if(!regressionDevice::parse(argc,argv,3) || (std::strcmp(argv[1],"pgs") && std::strcmp(argv[1],"tgs")) ||
       (std::strcmp(argv[2],"0") && std::strcmp(argv[2],"4")))
    {
        std::fprintf(stderr,"Usage: MixedCcd pgs|tgs 0|4 [--device index] [--validation]\n");
        return 2;
    }
    std::printf("CONFIG device=%s validation=%d\n",argc==5?argv[4]:"auto",int(regressionDevice::config.enableValidation));
    std::fflush(stdout);
    PxDefaultAllocator alloc;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,alloc,errors);
    if(!foundation) return 1;
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(argv[2][0]=='4'?4u:0u);
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    const bool ok=sdk && cpu && ctx && run(*sdk,*ctx,*cpu,!std::strcmp(argv[1],"tgs"));
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    foundation->release();
    std::printf("RESULT solver=%s workers=%s mixed=%d sdkErrors=%d\n",argv[1],argv[2],int(ok),int(errors.failed.load()));
    return ok && !errors.failed?0:1;
}
