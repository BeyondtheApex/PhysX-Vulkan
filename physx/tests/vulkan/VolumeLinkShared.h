// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <PxPhysicsAPI.h>
#include <initializer_list>
#include <extensions/PxDeformableVolumeExt.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include <PxVulkanDeformableVolume.h>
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
struct World
{
    PxScene* scene=nullptr;
    PxArticulationReducedCoordinate* tree=nullptr;
    PxArticulationLink *root=nullptr,*child=nullptr;
    PxRigidDynamic* rigid=nullptr;
    PxMaterial* contact=nullptr;
    PxDeformableAttachment *anchor=nullptr,*second=nullptr;
    PxDeformableVolume* volume=nullptr;
    PxDeformableVolumeMesh* asset=nullptr;
    PxDeformableVolumeMaterial* material=nullptr;
    PxShape* shape=nullptr;
    ~World()
    {
        PX_RELEASE(second);
        PX_RELEASE(anchor);
        PX_RELEASE(rigid);
        PX_RELEASE(tree);
        PX_RELEASE(contact);
        PX_RELEASE(volume);
        PX_RELEASE(shape);
        PX_RELEASE(material);
        PX_RELEASE(asset);
        PX_RELEASE(scene);
    }
};
using V=PxDeformableVolumeDataFlag;
struct Snapshot
{
    PxVec4 volume[16],reports[2];
    bool transfer(Context& ctx,World& w,bool upload)
    {
#ifdef TEST_CUDA
        PxScopedCudaLock lock(ctx);
        auto copy=[&](PxVec4* device,PxVec4* host,PxU32 n)
        {
            const auto addr=reinterpret_cast<CUdeviceptr>(device);
            auto* driver=ctx.getCudaContext();
            return device && !(upload?driver->memcpyHtoD(addr,host,n*16):driver->memcpyDtoH(host,addr,n*16));
        };
        if(!copy(w.volume->getSimPositionInvMassBufferD(),volume,4) ||
           !copy(w.volume->getSimVelocityBufferD(),volume+4,4) ||
           !copy(w.volume->getPositionInvMassBufferD(),volume+8,4) ||
           !copy(w.volume->getRestPositionBufferD(),volume+12,4)) return false;
        if(upload) w.volume->markDirty(V::eALL);
        return true;
#else
        PX_UNUSED(ctx);
        PxVulkanVolumeHostData v={volume,volume+4,volume+8,volume+12,4,4};
        if(upload) return PxUploadVulkanVolumeData(*w.volume,v,V::eALL);
        return PxDownloadVulkanVolumeData(*w.volume,v,V::eALL);
#endif
    }
    bool report(World& w)
    {
        const auto b=w.volume->getWorldBounds(1.f);
        if(!b.isValid() || b.isEmpty()) return false;
        reports[0]=PxVec4(b.minimum,w.volume->getWakeCounter());
        reports[1]=PxVec4(b.maximum,w.volume->isSleeping()?1.f:0.f);
        return true;
    }
};
static_assert(sizeof(Snapshot)==18*16,"Canonical body state");

bool makeVolume(PxPhysics& sdk,World& w,Snapshot& s,float friction)
{
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    auto& insert=sdk.getPhysicsInsertionCallback();
    const PxVec3 p[]={{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
    const PxU32 ids[]={0,1,2,3};
    PxTetrahedronMeshDesc t;
    t.points.data=p; t.points.stride=sizeof(PxVec3); t.points.count=4;
    t.tetrahedrons.data=ids; t.tetrahedrons.stride=16; t.tetrahedrons.count=1;
    auto* asset=w.asset=PxCreateDeformableVolumeMesh(params,t,t,PxDeformableVolumeSimulationDataDesc(),insert);
    auto* vm=w.material=sdk.createDeformableVolumeMaterial(1024.f,.25f,friction);
    const auto flags=PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE;
    auto* vs=w.shape=asset && vm?sdk.createShape(PxTetrahedronMeshGeometry(asset->getCollisionMesh()),&vm,1,true,flags):nullptr;
    const bool volume=vs && w.volume->attachShape(*vs) &&
        w.volume->attachSimulationMesh(*asset->getSimulationMesh(),*asset->getDeformableVolumeAuxData());
    if(!volume) return false;

    if(!w.scene->addActor(*w.volume)) return false;
    w.volume->setSolverIterationCounts(4,1);
    w.volume->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
    for(PxU32 i=0;i<4;++i)
    {
        s.volume[i]=s.volume[i+8]=PxVec4(p[i],1);
        s.volume[i+4]=PxVec4(PxZero);
        s.volume[i+12]=PxVec4(p[i],0);
    }
    return true;
}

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

bool simulate(World& w,Context& ctx,Snapshot& s,Trace& trace,PxU32 frame,PxU32 mode)
{
    PxU32 status=0;
    if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status ||
       !s.transfer(ctx,w,false) || !s.report(w)) return false;
    if(!frame)
    {
        std::printf("Mode %u first vy link %.9g volume %.9g\n",mode,((mode&4)?w.child:w.root)->getLinearVelocity().y,s.volume[4].y);
        if((mode&2) && !(s.volume[4].y>0.f)) return false;
    }
    if(!trace.compare(s.volume,16,frame,"volume") || !trace.compare(s.reports,2,frame,"reports")) return false;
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
