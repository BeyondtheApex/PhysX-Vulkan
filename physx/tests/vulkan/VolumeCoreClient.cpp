// SPDX-License-Identifier: Apache-2.0
#include "VolumeLinkShared.h"
#include <geometry/PxConvexCoreGeometry.h>

namespace {
#if defined(TEST_VOLUME_CORE_DEEP) && defined(TEST_VOLUME_CORE_FILTER)
#error Build the deep-overlap and filter controls independently.
#endif

#ifdef TEST_VOLUME_CORE_FILTER
struct Mask
{
    PxDeformableElementFilter* value=nullptr;
    ~Mask() { PX_RELEASE(value); }
    bool create(PxPhysics& sdk,PxDeformableVolume* volume,PxRigidActor* actor,PxU32 side)
    {
        PxDeformableElementFilterData d;
        d.actor[side]=volume;
        d.actor[1-side]=actor;
        // Filter collision tetrahedron 0. Rigid endpoints take no indices.
        const PxU32 size=1,index=0;
        d.groupElementCounts[side]={&size,sizeof(size),1};
        d.groupElementIndices[side]={&index,sizeof(index),1};
        value=sdk.createDeformableElementFilter(d);
        if(!value) return false;
        PxActor *a=nullptr,*b=nullptr;
        value->getActors(a,b);
        return a==d.actor[0] && b==d.actor[1];
    }
};
#endif

PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return PxFilterFlag::eDEFAULT;
}

PxConvexCoreGeometry geometry(PxU32 kind)
{
    constexpr float m=.03125f;
    switch(kind)
    {
        case 0: return {PxConvexCore::Point(),.125f};
        case 1: return {PxConvexCore::Segment(.1875f),m};
        case 2: return {PxConvexCore::Box(.1875f,.125f,.125f),m};
        case 3: return {PxConvexCore::Ellipsoid(.09375f,.0625f,.0625f),m};
        case 4: return {PxConvexCore::Cylinder(.1875f,.0625f),m};
        default: return {PxConvexCore::Cone(.1875f,.0625f),m};
    }
}

struct Fixed
{
    PxRigidStatic* body=nullptr;
    ~Fixed() { PX_RELEASE(body); }
};
bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    Fixed fixed;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=filter;
    desc.gravity=PxVec3(-1,0,0);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
    w.volume=sdk.createDeformableVolume(ctx);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.volume=PxCreateVulkanDeformableVolume(sdk,ctx);
#endif
    Snapshot s;
    if(!w.scene || !w.volume || !makeVolume(sdk,w,s,.25f) || !s.transfer(ctx,w,true)) return false;
    w.contact=sdk.createMaterial(.375f,.25f,0);
#ifdef TEST_VOLUME_CORE_DEEP
    // The uninflated point or positive X end crosses the tetrahedron face.
    const PxTransform pose((mode>>2)==0?.0078125f:-.0859375f,.25f,.25f);
#else
    const PxTransform pose(-.1171875f,.25f,.25f);
#endif
    if(mode&2)
    {
        w.rigid=sdk.createRigidDynamic(pose);
        if(!w.rigid) return false;
        w.rigid->setMass(1.5f);
        w.rigid->setMassSpaceInertiaTensor(PxVec3(.25f,.3125f,.375f));
        w.rigid->setLinearVelocity(PxVec3(.125f,.0625f,0));
    }
    else fixed.body=sdk.createRigidStatic(pose);
    PxRigidActor* actor=w.rigid?static_cast<PxRigidActor*>(w.rigid):fixed.body;
    if(!actor || !w.contact || !PxRigidActorExt::createExclusiveShape(*actor,geometry(mode>>2),*w.contact) ||
       !w.scene->addActor(*actor)) return false;
#ifdef TEST_VOLUME_CORE_FILTER
    Mask mask;
    if(!mask.create(sdk,w.volume,actor,mode&1)) return false;
#endif
    for(PxU32 frame=0;frame<8;++frame)
    {
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status ||
           !s.transfer(ctx,w,false) || !s.report(w)) return false;
        if(!frame)
        {
            const bool hit=s.volume[4].x!=s.volume[5].x || s.volume[4].x!=s.volume[6].x ||
                           s.volume[4].x!=s.volume[7].x;
            // First-step rigid free fall has no torque or lateral force.
            const PxVec3 freeVelocity(.125f-1.f/64.f,.0625f,0);
            const float dv=w.rigid?(w.rigid->getLinearVelocity()-freeVelocity).magnitude():0;
            const float dw=w.rigid?w.rigid->getAngularVelocity().magnitude():0;
            std::printf("Impact mode=%u volume=%u dynamic=%u dv=%.9g dw=%.9g\n",
                        mode,PxU32(hit),PxU32(w.rigid!=nullptr),dv,dw);
            if(w.rigid && ((dv>1.e-6f)!=hit || (dw>1.e-6f)!=hit)) return false;
#ifndef TEST_VOLUME_CORE_FILTER
            if(!hit) return false;
#elif !defined(TEST_CUDA)
            if(hit) return false;
#endif
        }
        if(!trace.compare(s.volume,16,frame,"volume") || !trace.compare(s.reports,2,frame,"reports")) return false;
        if(w.rigid)
        {
            const auto t=w.rigid->getGlobalPose();
            const PxVec4 state[]={PxVec4(t.p,0),PxVec4(t.q.x,t.q.y,t.q.z,t.q.w),
                PxVec4(w.rigid->getLinearVelocity(),0),PxVec4(w.rigid->getAngularVelocity(),0)};
            if(!trace.compare(state,4,frame,"rigid")) return false;
        }
    }
    return true;
}
}

int main(int argc,char** argv)
{
    PxU32 modes[24];
    for(PxU32 i=0;i<24;++i) modes[i]=i;
#ifdef TEST_VOLUME_CORE_FILTER
    return sceneTraceMain(argc,argv,"Volume core filter",modes,run);
#elif defined(TEST_VOLUME_CORE_DEEP)
    return sceneTraceMain(argc,argv,"Volume core deep",modes,run);
#else
    return sceneTraceMain(argc,argv,"Volume core",modes,run);
#endif
}
