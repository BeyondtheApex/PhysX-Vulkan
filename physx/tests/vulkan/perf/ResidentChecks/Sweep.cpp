// SPDX-License-Identifier: Apache-2.0
#include "Check.h"
#include <vector>
#include <algorithm>
#include <mutex>

using namespace physx;
namespace {
constexpr float dt=1.f/64.f;

struct Events final:PxSimulationEventCallback {
    static constexpr unsigned N=4097;
    std::mutex lock;
    unsigned counts[3]={};
    std::vector<unsigned> visit=std::vector<unsigned>(N);
    bool valid=true;
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,const PxU32) override {}
    static PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                                PxPairFlags& flags,const void*,PxU32) {
        flags=PxPairFlag::eDETECT_DISCRETE_CONTACT|PxPairFlag::eNOTIFY_TOUCH_FOUND|
              PxPairFlag::eNOTIFY_TOUCH_PERSISTS|PxPairFlag::eNOTIFY_TOUCH_LOST;
        return PxFilterFlag::eDEFAULT;
    }
    void onContact(const PxContactPairHeader& h,const PxContactPair* p,PxU32 n) override {
        std::lock_guard<std::mutex> guard(lock);
        const auto a=size_t(h.actors[0]->userData),b=size_t(h.actors[1]->userData);
        if(n!=1 || (a^b)!=1 || a>=2*N || visit[a/2]) {valid=false;return;}
        unsigned bits=0;
        for(unsigned j=0;j<3;++j){
            const PxPairFlag::Enum f[]={PxPairFlag::eNOTIFY_TOUCH_FOUND,PxPairFlag::eNOTIFY_TOUCH_PERSISTS,PxPairFlag::eNOTIFY_TOUCH_LOST};
            if(p[0].events&f[j]){++counts[j];bits|=1u<<j;}
        }
        if(!bits) valid=false;
        visit[a/2]=bits;
    }
};
struct World {
    PxScene* scene=nullptr;
    PxMaterial* mat=nullptr;
    std::vector<PxRigidDynamic*> actors;
    ~World(){PX_RELEASE(scene);for(auto*& actor:actors) PX_RELEASE(actor);PX_RELEASE(mat);}
};
bool sweep(PxPhysics& sdk,PxVulkanContext& ctx,PxCpuDispatcher& cpu,bool tgs){
    Events events;
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.gravity=PxVec3(0.f);
    desc.cpuDispatcher=&cpu;
    desc.filterShader=Events::filter;
    desc.simulationEventCallback=&events;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_PCM|PxSceneFlag::eDISABLE_SLEEPING;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.mat=sdk.createMaterial(.5f,.5f,0.f);
    if(!w.scene || !w.mat) return false;
    constexpr unsigned n=Events::N*2;
    auto pose=[](unsigned i,unsigned frame) {
        unsigned t=frame%20;
        if(t>10) t=20-t;
        return PxVec3(float((i/2)%80)*2.f,(i&1?1.f:-1.f)*(.4296875f-float(t)/32.f),float(i/160)*2.f);
    };
    for(unsigned i=0;i<n;++i) {
        auto* a=sdk.createRigidDynamic(PxTransform(pose(i,0)));
        if(!a) return false;
        w.actors.push_back(a);
        a->userData=reinterpret_cast<void*>(size_t(i));
        if(!PxRigidActorExt::createExclusiveShape(*a,PxSphereGeometry(.25f),*w.mat) || !w.scene->addActor(*a)) return false;
        a->setLinearDamping(0);
    }
    for(unsigned f=0;f<80;++f){
        if(f==40){
            for(unsigned i=0;i<n;i+=7) w.scene->removeActor(*w.actors[i]);
            for(unsigned i=n;i>0;--i) if(!((i-1)%7) && !w.scene->addActor(*w.actors[i-1])) return false;
        }
        if(f%10==0)
            for(unsigned i=0;i<n;++i) w.actors[i]->setLinearVelocity(PxVec3(0,(i&1?-2.f:2.f)*(f%20==0?1.f:-1.f),0));
        std::fill(events.visit.begin(),events.visit.end(),0u);
        PxU32 err=0;
        if(!w.scene->simulate(dt)||!w.scene->fetchResults(true,&err)||err||!events.valid) return false;
        const unsigned phase=f%20;
        const unsigned wanted=phase==6?1u:phase==15?4u:phase>6 && phase<15?2u:0u;
        for(unsigned i=0;i<n;++i) {
            const auto observed=events.visit[i/2];
            if(observed!=wanted || w.actors[i]->getGlobalPose().p!=pose(i,f+1)){
                std::printf("Mismatch f=%u body=%u events=%u expected=%u y=%g expected=%g\n",f,i,observed,wanted,
                             w.actors[i]->getGlobalPose().p.y,pose(i,f+1).y);return false;
            }
        }
    }
    std::printf("Sweep 80 frames 8194 actors found=%u persist=%u lost=%u\n",events.counts[0],events.counts[1],events.counts[2]);
    return true;
}
}
int main(int argc,char** argv)
{
    if(!options(argc,argv,2) || (std::strcmp(argv[1],"pgs") && std::strcmp(argv[1],"tgs")))
    {
        std::fprintf(stderr,"Usage: Sweep pgs|tgs [--device index] [--validation]\n");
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

    const bool ok=sdk && cpu && ctx && sweep(*sdk,*ctx,*cpu,tgs);
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    foundation->release();
    std::printf("RESULT solver=%s sweep=%d sdkErrors=%d\n",argv[1],int(ok),int(errors.failed.load()));
    return ok && !errors.failed?0:1;
}
