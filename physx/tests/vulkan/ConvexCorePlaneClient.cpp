// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#include <geometry/PxConvexCoreGeometry.h>

namespace {
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT|PxPairFlag::eNOTIFY_TOUCH_FOUND|PxPairFlag::eNOTIFY_TOUCH_LOST|
          PxPairFlag::eNOTIFY_TOUCH_PERSISTS|PxPairFlag::eNOTIFY_CONTACT_POINTS;
    return PxFilterFlag::eDEFAULT;
}
struct World final : PxSimulationEventCallback
{
    PxScene* scene=nullptr;
    PxRigidDynamic* actor=nullptr;
    PxRigidStatic* plane=nullptr;
    PxMaterial* material=nullptr;
    PxVec4 points[12];
    PxU32 events=0,count=0;
    bool valid=true,found=false;
    ~World()
    {
        PX_RELEASE(scene);
        PX_RELEASE(actor);
        PX_RELEASE(plane);
        PX_RELEASE(material);
    }
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,const PxU32) override {}
    void onContact(const PxContactPairHeader&,const PxContactPair* pairs,PxU32 n) override
    {
        if(n!=1 || events || pairs[0].contactCount>4) { valid=false; return; }
        events=PxU32(pairs[0].events);
        PxContactPairPoint data[4];
        count=pairs[0].extractContacts(data,4);
        if(count!=pairs[0].contactCount) valid=false;
        if(count && (events&PxPairFlag::eNOTIFY_TOUCH_FOUND)) found=true;
        for(PxU32 i=0;i<count;++i)
        {
            points[3*i]=PxVec4(data[i].position,data[i].separation);
            points[3*i+1]=PxVec4(data[i].normal,0);
            points[3*i+2]=PxVec4(data[i].impulse,0);
        }
    }
};

PxConvexCoreGeometry geometry(PxU32 kind)
{
    const float m=.0625f;
    switch(kind)
    {
        case 0: return {PxConvexCore::Point(),.3125f};
        case 1: case 6: return {PxConvexCore::Segment(.5f),m};
        case 2: case 7: return {PxConvexCore::Box(.5f,.375f,.25f),m};
        case 3: case 8: return {PxConvexCore::Ellipsoid(.25f,.1875f,.125f),m};
        case 4: case 9: case 14: return {PxConvexCore::Cylinder(.5f,.1875f),m};
        case 10: return {PxConvexCore::Ellipsoid(0,.1875f,.125f),m};
        case 11: return {PxConvexCore::Ellipsoid(0,.1875f,0),m};
        default: return {PxConvexCore::Cone(.5f,.1875f),m};
    }
}

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    PxU32 kind=mode%16;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.filterShader=filter;
    desc.simulationEventCallback=&w;
    desc.gravity=PxVec3(-9.8125f,0,0);
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode<16?PxSolverType::ePGS:PxSolverType::eTGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
    if(!w.scene) return false;
    w.material=sdk.createMaterial(.375f,.25f,0);
    w.plane=sdk.createRigidStatic(PxTransform(PxIdentity));
    // Six axial tests, four side or tilted contacts, two degenerate
    // ellipsoids, cone apex and flank, tilted cylinder cap and cone rim.
    const float angles[]={0,0,0,0,0,0,PxHalfPi,.625f,.625f,PxHalfPi,0,0,PxPi,1.93f,.0625f,.625f};
    const float heights[]={.3125f,.3125f,.3125f,.3125f,.3125f,.3125f,.0625f,.375f,.292f,.25f,.0625f,.0625f,
                           .3125f,.15f,.323f,.375f};
    const PxTransform pose(PxVec3(heights[kind]-.00390625f,.25f,-.125f),PxQuat(angles[kind],PxVec3(0,0,1)));
    w.actor=sdk.createRigidDynamic(pose);
    if(!w.actor || !w.plane || !w.material ||
       !PxRigidActorExt::createExclusiveShape(*w.actor,geometry(kind),*w.material) ||
       !PxRigidActorExt::createExclusiveShape(*w.plane,PxPlaneGeometry(),*w.material)) return false;
    w.actor->setMass(1.5f);
    w.actor->setMassSpaceInertiaTensor(PxVec3(.25f,.3125f,.375f));
    w.actor->setLinearVelocity(PxVec3(-.25f,.125f,.0625f));
    w.scene->addActor(*w.plane);
    w.scene->addActor(*w.actor);
    for(PxU32 frame=0;frame<8;++frame)
    {
        w.events=w.count=0;
        for(auto& point:w.points) point=PxVec4(0.f);
        w.scene->simulate(1.f/64.f);
        PxU32 error=0;
        if(!w.scene->fetchResults(true,&error) || error || !w.valid) return false;
        const PxTransform t=w.actor->getGlobalPose();
        const PxVec4 body[]={PxVec4(t.p,float(w.count)),PxVec4(t.q.x,t.q.y,t.q.z,t.q.w),
            PxVec4(w.actor->getLinearVelocity(),float(w.events)),PxVec4(w.actor->getAngularVelocity(),0)};
        if(!trace.compare(w.points,12,frame,"contacts") || !trace.compare(body,4,frame,"body")) return false;
    }
    return w.found;
}
}

int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
                         16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31};
    return sceneTraceMain(argc,argv,"Convex core vs plane",modes,run);
}
