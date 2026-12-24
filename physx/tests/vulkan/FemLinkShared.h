// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <PxPhysicsAPI.h>
#include <initializer_list>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include "RegressionDevice.h"
#endif
#include <cstdio>
#include <cmath>
#include <cstring>
using namespace physx;

namespace {
#ifdef TEST_CUDA
using Context=PxCudaContextManager;
struct Hook final : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
#else
using Context=PxVulkanContext;
#endif
struct Trace
{
    FILE* file=nullptr;
    PxU32 samples=0,errors=0,different=0;
    float peak=0;
    bool compare(const PxVec4* values,PxU32 n,PxU32 frame,const char* label)
    {
        for(PxU32 i=0;i<n;++i) if(!values[i].isFinite()) return false;
        samples+=4*n;
#ifdef TEST_CUDA
        PX_UNUSED(frame); PX_UNUSED(label);
        return std::fwrite(values,16,n,file)==n;
#else
        if(n>16) return false;
        PxVec4 reference[16];
        if(std::fread(reference,16,n,file)!=n) return false;
        for(PxU32 i=0;i<n;++i)
        {
            if(!reference[i].isFinite()) return false;
            for(PxU32 j=0;j<4;++j)
            {
                const float a=reference[i][j],b=values[i][j],diff=std::abs(a-b);
                peak=PxMax(peak,diff);
                if(std::memcmp(&a,&b,4)) ++different;
                if(diff>1e-6f)
                {
                    if(!errors) std::printf("First difference frame=%u %s[%u][%u] CUDA %.9g Vulkan %.9g\n",frame,label,i,j,a,b);
                    ++errors;
                }
            }
        }
        return true;
#endif
    }
};

#ifdef TEST_FEM_LINK_MULTI_HIT
// Two different moment arms on the same link exercise per-link mass
// splitting. The element filter must suppress both shapes together.
inline bool addSecondHit(PxPhysics& sdk,PxArticulationLink& link,PxMaterial& material)
{
    auto* sphere=sdk.createShape(PxSphereGeometry(.125f),material,true);
    if(!sphere) return false;
    sphere->setLocalPose(PxTransform(PxVec3(.1875f,0,0)));
    const bool attached=link.attachShape(*sphere);
    sphere->release();
    return attached;
}
#endif

template<class World>
bool compareLinkBodies(World& w,Trace& trace,PxU32 frame)
{
    PxRigidBody* bodies[]={w.root,w.child,w.rigid};
    const char* labels[]={"root","child","dynamic"};
    for(PxU32 i=0;i<(w.rigid?3u:2u);++i)
    {
        auto* body=bodies[i];
        const auto pose=body->getGlobalPose();
        const PxVec4 values[]={PxVec4(pose.p,0),PxVec4(pose.q.x,pose.q.y,pose.q.z,pose.q.w),
                               PxVec4(body->getLinearVelocity(),0),PxVec4(body->getAngularVelocity(),0)};
        if(!trace.compare(values,4,frame,labels[i])) return false;
    }
    return true;
}

// Shared two-link fixture. Keep the tree, DOFs, velocities and optional
// dynamic body identical for vertex, triangle and tetrahedral attachments.
template<class World>
bool makeAttachmentTree(PxPhysics& sdk,World& w,PxU32 mode)
{
    w.tree=sdk.createArticulationReducedCoordinate();
    if(!w.tree) return false;
    w.tree->setSolverIterationCounts(4,1);
    w.tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,(mode&32)!=0);
    const PxVec3 center(-.125f,-.125f,-.125f);
    w.root=w.tree->createLink(nullptr,PxTransform(center));
    w.child=w.root?w.tree->createLink(w.root,PxTransform(center+PxVec3(.5f,0,0))):nullptr;
    if(!w.child) return false;
    w.root->setMass(2.f);
    w.root->setMassSpaceInertiaTensor(PxVec3(.5f,.75f,1.f));
    w.child->setMass(1.f);
    w.child->setMassSpaceInertiaTensor(PxVec3(.25f,.375f,.5f));
    auto* joint=w.child->getInboundJoint();
    joint->setParentPose(PxTransform(PxVec3(.25f,0,0)));
    joint->setChildPose(PxTransform(PxVec3(-.25f,0,0)));
    joint->setJointType(PxArticulationJointType::eREVOLUTE);
    joint->setMotion(PxArticulationAxis::eSWING2,PxArticulationMotion::eFREE);
    joint->setJointVelocity(PxArticulationAxis::eSWING2,.125f);
    if(!w.scene->addArticulation(*w.tree)) return false;
    if(!(mode&32)) w.tree->setRootLinearVelocity(PxVec3(0,.25f,0));
    if(mode&16)
    {
        w.rigid=sdk.createRigidDynamic(PxTransform(PxVec3(1,0,0)));
        if(!w.rigid) return false;
        w.rigid->setMass(1.5f);
        w.rigid->setMassSpaceInertiaTensor(PxVec3(.25f,.375f,.5f));
        w.rigid->setLinearVelocity(PxVec3(0,0,.125f));
        if(!w.scene->addActor(*w.rigid)) return false;
    }
    return true;
}

template<class World,class Deformable,class Attach,class Simulate>
bool exerciseAnchors(PxPhysics& sdk,World& w,Deformable*& deformable,PxU32 mode,Attach attach,Simulate step)
{
    auto* target=mode&4?w.child:w.root;
    if(mode&2)
    {
        w.anchor=attach(sdk,w,target,(mode&8)!=0,(mode&4)!=0,0);
        if(!w.anchor) return false;
        PxActor *x=nullptr,*y=nullptr;
        w.anchor->getActors(x,y);
        if((mode&4?y:x)!=deformable || (mode&4?x:y)!=target) return false;
#ifdef TEST_VULKAN_REBIND
        // Reinsert both endpoints of a live anchor, in both possible
        // orders. Compare the same 16 simulated frames with stock CUDA.
        w.scene->removeArticulation(*w.tree);
        w.scene->removeActor(*deformable);
        if((mode&1) && !w.scene->addActor(*deformable)) return false;
        if(!w.scene->addArticulation(*w.tree)) return false;
        if(!(mode&1) && !w.scene->addActor(*deformable)) return false;
        if(!(mode&32)) w.tree->setRootLinearVelocity(PxVec3(0,.25f,0));
#endif
    }
    if(w.rigid)
    {
        w.second=attach(sdk,w,w.rigid,false,false,1);
        if(!w.second) return false;
    }
    for(PxU32 frame=0;frame<16;++frame)
    {
        if(frame==4 && w.anchor) w.anchor->updatePose(PxTransform(PxVec3(.0078125f,0,0)));
        if(frame==12) PX_RELEASE(w.anchor);
        if(!step(frame)) return false;
    }
#ifdef TEST_VULKAN_REBIND
    if(mode&2)
    {
        // Each surviving attachment must clear only its released endpoint.
        w.anchor=attach(sdk,w,target,(mode&8)!=0,(mode&4)!=0,0);
        if(!w.anchor) return false;
        auto endpoints=[&](PxActor* body)
        {
            PxActor *x=nullptr,*y=nullptr;
            w.anchor->getActors(x,y);
            if((mode&4?y:x)!=deformable || (mode&4?x:y)!=body) return false;
            if(w.second)
            {
                w.second->getActors(x,y);
                if(x!=deformable || y!=w.rigid) return false;
            }
            return true;
        };
        if(mode&1)
        {
            PX_RELEASE(deformable);
            if(!endpoints(target)) return false;
        }
        PX_RELEASE(w.tree);
        if(!endpoints(nullptr)) return false;
        if(deformable)
        {
            PX_RELEASE(deformable);
            if(!endpoints(nullptr)) return false;
        }
    }
#endif
    return true;
}

template<size_t Count,class Run>
int linkMain(int argc,char** argv,const char* label,const PxU32 (&modes)[Count],Run run)
{
#ifdef TEST_CUDA
    if(argc!=2) return 1;
    const char* openMode="wb";
#else
    if(!regressionDevice::parse(argc,argv,2)) return 1;
    const char* openMode="rb";
#endif
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* ctx=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=ctx && ctx->contextIsValid() && PxGetPhysicsGpu();
#else
    regressionDevice::config.enableValidation=true;
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    bool ok=ctx!=nullptr;
#endif
    Trace total;
    ok=ok && cpu && sdk && !fopen_s(&total.file,argv[1],openMode);
    for(PxU32 mode:modes)
    {
        if(!ok) break;
        Trace trace{total.file};
        ok=run(*sdk,*ctx,*cpu,mode,trace);
        std::printf("Mode %u %s %u components, %u outliers, peak %.9g, %u bit differences\n",mode,ok?"complete":"failed",
                    trace.samples,trace.errors,trace.peak,trace.different);
        total.samples+=trace.samples;
        total.errors+=trace.errors;
        total.peak=PxMax(total.peak,trace.peak);
        total.different+=trace.different;
    }
#ifndef TEST_CUDA
    if(ok && (std::fgetc(total.file)!=EOF || std::ferror(total.file))) ok=false;
#endif
    if(total.file && std::fclose(total.file)) ok=false;
    std::printf("%s full: %u components, %u outliers, peak %.9g, %u bit differences\n",
                label,total.samples,total.errors,total.peak,total.different);
    if(cpu) cpu->release();
    if(ctx) ctx->release();
    if(sdk) sdk->release();
    foundation->release();
    return !ok?1:total.errors?2:0;
}
}
