// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#include <geometry/PxConvexCoreGeometry.h>
#ifndef TEST_CUDA
#include "PxVulkanDeformableSurface.h"
#endif
#pragma warning(push)
#pragma warning(disable:4505)
#include "SurfacePinCases.h"
#pragma warning(pop)

namespace {
#if defined(TEST_CORE_FILTER) && defined(TEST_CORE_GRID)
#error Build the single-triangle filter and grid controls separately.
#endif
PxConvexCoreGeometry geometry(PxU32 kind)
{
    switch(kind)
    {
        case 0: return {PxConvexCore::Point(),.25f};
        case 1: return {PxConvexCore::Segment(.375f),.25f};
        case 2: return {PxConvexCore::Box(.375f,.25f,.375f),.0625f};
        case 3: return {PxConvexCore::Ellipsoid(.1875f,.125f,.1875f),.0625f};
        case 4: return {PxConvexCore::Cylinder(.375f,.1875f),.0625f};
        default: return {PxConvexCore::Cone(.375f,.1875f),.0625f};
    }
}

bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 test,Trace& trace)
{
    const PxU32 mode=(test&1)|10u|((test&2)?20u:0u);
#ifdef TEST_CORE_GRID
    constexpr PxU32 kind=7,n=25;
#else
    constexpr PxU32 kind=6,n=3;
#endif
    const bool moving=(test&4)!=0;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    setupPinnedSurfaceScene(desc,mode,kind);
#ifdef TEST_CUDA
    desc.cudaContextManager=&gpu;
    auto* scene=sdk.createScene(desc);
    auto* actor=sdk.createDeformableSurface(gpu);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,gpu);
    auto* actor=PxCreateVulkanDeformableSurface(sdk,gpu);
#endif
    PxVec4 state[3*n];
    bool ok=scene && actor;
#ifdef TEST_CUDA
    auto transfer=[&](PxDeformableSurface* item,PxVec4* values,bool upload){
        gpu.acquireContext();
        auto* ctx=gpu.getCudaContext();
        PxVec4* fields[]={item->getPositionInvMassBufferD(),item->getVelocityBufferD(),item->getRestPositionBufferD()};
        bool valid=true;
        for(PxU32 i=0;i<3;++i)
        {
            CUdeviceptr device=reinterpret_cast<CUdeviceptr>(fields[i]);
            PxVec4* host=values+i*n;
            valid&=(upload?ctx->memcpyHtoD(device,host,16*n):ctx->memcpyDtoH(host,device,16*n))==0;
        }
        gpu.releaseContext();
        if(upload && valid) item->markDirty(PxDeformableSurfaceDataFlag::eALL);
        return valid;
    };
#else
    auto transfer=[&](PxDeformableSurface* item,PxVec4* values,bool upload){
        PxVulkanSurfaceHostData data={values,values+n,values+2*n,n};
        return upload?PxUploadVulkanSurfaceData(*item,data,PxDeformableSurfaceDataFlag::eALL):
                      PxDownloadVulkanSurfaceData(*item,data,PxDeformableSurfaceDataFlag::eALL);
    };
#endif
    ok=ok && setupPinnedSurface(sdk,*actor,*scene,mode,state,kind) && transfer(actor,state,true);
    const PxTransform pose(PxVec3(.25f,.25f,-.26953125f),PxQuat(test&2?.125f:0.f,PxVec3(0,0,1)));
    auto* material=sdk.createMaterial(.375f,.25f,0);
    auto* dynamic=moving?sdk.createRigidDynamic(pose):nullptr;
    PxRigidActor* rigid=moving?static_cast<PxRigidActor*>(dynamic):sdk.createRigidStatic(pose);
    auto* shape=rigid && material?PxRigidActorExt::createExclusiveShape(*rigid,geometry(test/8),*material):nullptr;
    if(shape) shape->setContactOffset(.03125f);
#ifdef TEST_CORE_GRID
    // Mix all three contiguous shape arrays. Two extra contacts stress
    // vertex sharing, the motion table and the offset of the box records.
    auto* ball=shape?PxRigidActorExt::createExclusiveShape(*rigid,PxSphereGeometry(.25f),*material):nullptr;
    auto* box=shape?PxRigidActorExt::createExclusiveShape(*rigid,PxBoxGeometry(.125f,.125f,.25f),*material):nullptr;
    if(ball) ball->setLocalPose(PxTransform(PxVec3(2,0,0)));
    if(box) box->setLocalPose(PxTransform(PxVec3(0,2,0)));
    ok=ok && ball && box;
#endif
    if(dynamic)
    {
        dynamic->setMass(1.5f);
        dynamic->setMassSpaceInertiaTensor(PxVec3(.25f,.1875f,.3125f));
        dynamic->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);
    }
    ok=ok && shape && scene->addActor(*rigid);
#ifdef TEST_CORE_FILTER
    // One triangle covers every surface vertex. Keep its mask alive
    // across rigid removal and reinsertion in the loop below.
    auto* mask=ok?filterSurface(sdk,*actor,*rigid,mode,false,(test&1)!=0):nullptr;
    ok=ok && mask;
#endif
    bool responseValid=false;
    for(PxU32 f=0;ok && f<pinFrames;++f)
    {
        if(f==6) scene->removeActor(*rigid);
        if(f==9 && !scene->addActor(*rigid)) { ok=false; break; }
        PxU32 error=0;
        ok=scene->simulate(1.f/64.f) && scene->fetchResults(true,&error) && !error && transfer(actor,state,false);
        if(!ok) break;
        const auto bounds=actor->getWorldBounds(1.f);
        const auto x=rigid->getGlobalPose();
        const PxVec4 values[]={PxVec4(bounds.minimum,actor->getWakeCounter()),PxVec4(bounds.maximum,float(actor->isSleeping())),
            PxVec4(x.p,0),PxVec4(x.q.x,x.q.y,x.q.z,x.q.w),
            PxVec4(dynamic?dynamic->getLinearVelocity():PxVec3(0),0),PxVec4(dynamic?dynamic->getAngularVelocity():PxVec3(0),0)};
#ifdef TEST_CORE_FILTER
        if(f==0) responseValid=state[n].z<=-.25f && state[n+1].z<=-.25f;
        if(dynamic && (!dynamic->getLinearVelocity().isZero() || !dynamic->getAngularVelocity().isZero()))
            ok=false;
#else
        if(f==0) responseValid=state[n].z>-.25f || state[n+1].z>-.25f;
#endif
        ok=ok && bounds.isValid() && !bounds.isEmpty();
        for(PxU32 i=0;ok && i<3*n;i+=16)
            ok=trace.compare(state+i,PxMin(16u,3*n-i),f,"surface");
        if(ok) ok=trace.compare(values,6,f,"body");
    }
#ifdef TEST_CORE_FILTER
    PX_RELEASE(mask);
#endif
    PX_RELEASE(actor);
    PX_RELEASE(rigid);
    PX_RELEASE(material);
    PX_RELEASE(scene);
    return ok && responseValid;
}
}
int main(int argc,char** argv)
{
    PxU32 modes[48];
    for(PxU32 i=0;i<48;i++) modes[i]=i;
#ifdef TEST_CORE_FILTER
    return sceneTraceMain(argc,argv,"Surface convex core filter",modes,run);
#elif defined(TEST_CORE_GRID)
    return sceneTraceMain(argc,argv,"Surface convex core grid",modes,run);
#else
    return sceneTraceMain(argc,argv,"Surface convex core",modes,run);
#endif
}
