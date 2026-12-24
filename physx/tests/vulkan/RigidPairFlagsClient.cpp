// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"

namespace {
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                     PxPairFlags& flags,const void*,PxU32)
{
    using F=PxPairFlag;
    const PxU32 rule=a.word0|b.word0;
    const PxPairFlags notify=F::eNOTIFY_TOUCH_FOUND|F::eNOTIFY_TOUCH_LOST|F::eNOTIFY_TOUCH_PERSISTS;
    flags=PxPairFlags();
    switch(rule)
    {
        case 0: break;
        case 1: flags=F::eSOLVE_CONTACT; break;
        case 2: flags=notify; break;
        case 3: flags=notify|F::eSOLVE_CONTACT|F::eNOTIFY_CONTACT_POINTS; break;
        case 4: flags=notify|F::eDETECT_DISCRETE_CONTACT|F::eNOTIFY_CONTACT_POINTS; break;
        case 5: flags=notify|F::eCONTACT_DEFAULT|F::eNOTIFY_CONTACT_POINTS; break;
        default: return PxFilterFlag::eKILL;
    }
    return PxFilterFlag::eDEFAULT;
}

struct World final : PxSimulationEventCallback
{
    PxScene* scene=nullptr;
    PxRigidDynamic* ball=nullptr;
    PxRigidActor* wall=nullptr;
    PxMaterial* material=nullptr;
    PxU32 found=0,lost=0,persist=0,points=0;
    ~World()
    {
        PX_RELEASE(scene);
        PX_RELEASE(ball);
        PX_RELEASE(wall);
        PX_RELEASE(material);
    }
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,PxU32) override {}
    void onContact(const PxContactPairHeader&,const PxContactPair* pairs,PxU32 n) override
    {
        for(PxU32 i=0;i<n;i++)
        {
            if(pairs[i].events&PxPairFlag::eNOTIFY_TOUCH_FOUND) ++found;
            if(pairs[i].events&PxPairFlag::eNOTIFY_TOUCH_PERSISTS) ++persist;
            if(pairs[i].events&PxPairFlag::eNOTIFY_TOUCH_LOST) ++lost;
            points+=pairs[i].contactCount;
        }
    }
};

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=filter;
    desc.simulationEventCallback=&w;
    desc.gravity=PxVec3(0);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
    w.material=sdk.createMaterial(0,0,0);
    const PxTransform pose(.7421875f,0,0);
    w.ball=sdk.createRigidDynamic(pose);
    PxRigidDynamic* mobile=mode&2?sdk.createRigidDynamic(PxTransform(PxIdentity)):nullptr;
    if(mode&2) w.wall=mobile;
    else w.wall=sdk.createRigidStatic(PxTransform(PxIdentity));
    if(!w.scene || !w.ball || !w.wall || !w.material) return false;
    auto* shape=PxRigidActorExt::createExclusiveShape(*w.ball,PxSphereGeometry(.25f),*w.material);
    if(!shape || !PxRigidActorExt::createExclusiveShape(*w.wall,PxBoxGeometry(.5f,1,1),*w.material)) return false;
    const PxU32 rule=mode>>2;
    shape->setSimulationFilterData(PxFilterData(rule,0,0,0));
    w.ball->setLinearVelocity(PxVec3(-.125f,0,0));
    if(!w.scene->addActor(*w.wall) || !w.scene->addActor(*w.ball)) return false;
    for(PxU32 frame=0;frame<10;frame++)
    {
        if(frame==2 || frame==6) shape->setSimulationFilterData(PxFilterData(4,0,0,0));
        if(frame==4) shape->setSimulationFilterData(PxFilterData(rule,0,0,0));
        if(frame==8) w.ball->setGlobalPose(PxTransform(2,0,0));
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status) return false;
        const PxVec4 values[]={
            PxVec4(w.ball->getGlobalPose().p,w.ball->getLinearVelocity().x),
            PxVec4(w.wall->getGlobalPose().p,mobile?mobile->getLinearVelocity().x:0),
            PxVec4(float(w.found),float(w.persist),float(w.lost),float(w.points))};
        std::printf("Flags %u frame %u reports %u/%u/%u points %u vx %.9g\n",
                    mode,frame,w.found,w.persist,w.lost,w.points,values[0].w);
        if(frame<2 && rule<4 && (w.found || w.points || values[0].w!=-.125f)) return false;
        if(!trace.compare(values,3,frame,"rigid and events")) return false;
    }
    return w.found && w.lost && w.points;
}
}

int main(int argc,char** argv)
{
    PxU32 modes[24];
    for(PxU32 i=0;i<24;++i) modes[i]=i;
    return sceneTraceMain(argc,argv,"Rigid pair flags",modes,run);
}
