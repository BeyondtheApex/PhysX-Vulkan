// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"

namespace {
PxFilterFlags notify(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eDETECT_DISCRETE_CONTACT | PxPairFlag::eNOTIFY_TOUCH_FOUND |
          PxPairFlag::eNOTIFY_TOUCH_LOST | PxPairFlag::eNOTIFY_TOUCH_PERSISTS;
    return PxFilterFlag::eDEFAULT;
}

struct Sample final : PxSimulationEventCallback
{
    PxRigidDynamic* body[5]={};
    PxU32 found=0,persist=0,lost=0,events=0;
    bool ok=true;
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,const PxU32) override {}
    void onContact(const PxContactPairHeader& h,const PxContactPair* pairs,PxU32 count) override
    {
        PxU32 i=0,j=0;
        while(i<5 && body[i]!=h.actors[0]) ++i;
        while(j<5 && body[j]!=h.actors[1]) ++j;
        if(i>=5 || j>=5 || i==j) { ok=false; return; }
        const PxU32 bit=1u<<(PxMax(i,j)*5+PxMin(i,j));
        for(PxU32 p=0;p<count;++p)
        {
            if(pairs[p].events&PxPairFlag::eNOTIFY_TOUCH_FOUND) found|=bit;
            if(pairs[p].events&PxPairFlag::eNOTIFY_TOUCH_PERSISTS) persist|=bit;
            if(pairs[p].events&PxPairFlag::eNOTIFY_TOUCH_LOST) lost|=bit;
            ++events;
        }
    }
};
struct World : PxUserAllocated
{
    PxScene* scene=nullptr;
    PxAggregate* left=nullptr;
    PxAggregate* right=nullptr;
    PxMaterial* material=nullptr;
    Sample sample;
    ~World()
    {
        PX_RELEASE(scene);
        PX_RELEASE(left);
        PX_RELEASE(right);
        for(auto*& b:sample.body) PX_RELEASE(b);
        PX_RELEASE(material);
    }
};

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    Sample& s=w.sample;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=notify;
    desc.gravity=PxVec3(PxZero);
    desc.simulationEventCallback=&s;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
    const bool self=(mode&2)!=0,env=(mode&4)!=0;
    w.left=sdk.createAggregate(2,2,PxGetAggregateFilterHint(PxAggregateType::eGENERIC,self));
    w.right=sdk.createAggregate(2,2,PxGetAggregateFilterHint(PxAggregateType::eGENERIC,!self));
    w.material=sdk.createMaterial(.5f,.5f,0);
    if(!w.left || !w.right || !w.material || !w.scene) return false;
    if(env && (!w.left->setEnvironmentID(1) || !w.right->setEnvironmentID(2))) return false;
    for(PxU32 i=0;i<5;++i)
    {
        auto* actor=s.body[i]=sdk.createRigidDynamic(PxTransform(PxVec3(i*.125f,0,0)));
        if(!actor || !PxRigidActorExt::createExclusiveShape(*actor,PxSphereGeometry(.5f),*w.material)) return false;
        actor->setSleepThreshold(0);
        if(i<4 && !(i<2?w.left:w.right)->addActor(*actor)) return false;
    }
    auto& scene=*w.scene;
    if(!scene.addAggregate(*w.left) || !scene.addActor(*s.body[4]) || !scene.addAggregate(*w.right)) return false;
    for(PxU32 f=0;f<16;++f)
    {
        s.events=s.found=s.persist=s.lost=0;
        if(f==2 || f==4 || f==6)
            s.body[0]->setGlobalPose(PxTransform(PxVec3(f==4?.125f:8.f,0,0)));
        if(f==7) s.body[4]->setGlobalPose(PxTransform(PxVec3(8.25f,0,0)));
        if(f==8) scene.removeAggregate(*w.right);
        if(f==9 && !scene.addAggregate(*w.right)) return false;
        if(f==10 && !w.left->removeActor(*s.body[1])) return false;
        if(f==11) s.body[1]->setGlobalPose(PxTransform(PxVec3(8.125f,0,0)));
        if(f==12)
        {
            scene.removeActor(*s.body[1]);
            if(!w.left->addActor(*s.body[1])) return false;
        }
        if(f==13) s.body[0]->setGlobalPose(PxTransform(PxVec3(0.f,0,0)));
        if(f==14) s.body[4]->setGlobalPose(PxTransform(PxVec3(.5f,0,0)));
        PxU32 status=0;
        if(!scene.simulate(1.f/64.f) || !scene.fetchResults(true,&status) || status || !s.ok) return false;
        if(!f) std::printf("Mode %u first found=%x reports=%u\n",mode,s.found,s.events);
        PxVec4 row(float(s.found),float(s.persist),float(s.lost),float(s.events));
        if(!trace.compare(&row,1,f,"events")) return false;
        PxVec4 poses[5];
        for(PxU32 i=0;i<5;++i) poses[i]=PxVec4(s.body[i]->getGlobalPose().p,float(s.body[i]->getAggregate()!=nullptr));
        if(!trace.compare(poses,5,f,"pose")) return false;
    }
    return true;
}
}
int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,4,5,6,7};
    return sceneTraceMain(argc,argv,"Aggregate",modes,run);
}
