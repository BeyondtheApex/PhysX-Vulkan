// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include "PxVulkanContext.h"
#include "PxVulkanDeformableSurface.h"
#include "RegressionDevice.h"
#endif
#include <cmath>
#include <cstdio>
#include <cstring>
using namespace physx;
#pragma warning(push)
#pragma warning(disable:4505)
#include "SurfacePinCases.h"
#pragma warning(pop)
namespace {
#ifdef TEST_CUDA
using Context=PxCudaContextManager;
struct Hook : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
#else
using Context=PxVulkanContext;
#endif
struct Result
{
    FILE* file=nullptr;
    PxU32 over=0,total=0;
    float peak=0;
    bool check(PxU32 kind,PxU32 mode,PxU32 frame,const float* values,PxU32 count)
    {
        for(PxU32 i=0;i<count;++i) if(!std::isfinite(values[i])) return false;
        total+=count;
#ifdef TEST_CUDA
        PX_UNUSED(kind); PX_UNUSED(mode); PX_UNUSED(frame);
        return std::fwrite(values,sizeof(float),count,file)==count;
#else
        float ref[64];
        if(count>64 || std::fread(ref,sizeof(float),count,file)!=count) return false;
        for(PxU32 i=0;i<count;++i)
        {
            if(!std::isfinite(ref[i])) return false;
            float d=std::fabs(ref[i]-values[i]);
            peak=PxMax(peak,d);
            if(d>1.e-5f && !over++)
                std::printf("First mismatch kind %u mode %u frame %u field %u CUDA %.9g Vulkan %.9g\n",
                            kind,mode,frame,i,ref[i],values[i]);
        }
        return true;
#endif
    }
};
static PxDeformableElementFilter* makeMask(PxPhysics& sdk,PxDeformableSurface& cloth,PxRigidActor& rigid,PxU32 side)
{
    PxDeformableElementFilterData d;
    d.actor[side]=&cloth;
    d.actor[1-side]=&rigid;
    const PxU32 index[]={0,0},size[]={1,0};
    d.groupElementCounts[side]={size,8,1};
    d.groupElementIndices[side]={index,8,1};
    return sdk.createDeformableElementFilter(d);
}
bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,PxU32 kind,Result& result,bool dynamic,bool diagnostic=false)
{
    const bool rigidFirst=kind==34;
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
    constexpr PxU32 n=3;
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
    auto addSurface=[&](){ return setupPinnedSurface(sdk,*actor,*scene,mode|8u,state,kind) && transfer(actor,state,true); };

    if(!rigidFirst) ok=ok && addSurface();
    auto* source=ok?addSurfaceObstacle(sdk,*scene,mode|8u,kind):nullptr;
    PxShape* shape=nullptr;
    PxMaterial* material=nullptr;
    ok=source && source->getShapes(&shape,1)==1 && shape->getMaterials(&material,1)==1;
    const PxTransform start=ok?source->getGlobalPose():PxTransform(PxIdentity);
    auto* body=ok?sdk.createRigidDynamic(start):nullptr;
    if(body)
    {
        if(dynamic)
        {
            body->setMass(2.f);
            body->setMassSpaceInertiaTensor(PxVec3(.2f,.25f,.375f));
            body->setLinearVelocity(PxVec3(.125f,.0625f,.125f));
            body->setAngularVelocity(PxVec3(.25f,0,0));
        }
        else body->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        auto* copy=PxRigidActorExt::createExclusiveShape(*body,shape->getGeometry(),*material);
        if(copy)
        {
            copy->setLocalPose(shape->getLocalPose());
            copy->setContactOffset(shape->getContactOffset());
            copy->setRestOffset(shape->getRestOffset());
        }
        ok=copy!=nullptr;
    }
    PX_RELEASE(source);
    ok=ok && body && scene->addActor(*body);
    if(rigidFirst) ok=ok && addSurface();
    // The far target still has a shape and a driver slot. Filtering it
    // must not remove a contact with another body or with a static actor.
    PxRigidActor* other=nullptr;
    if(ok && mode>=4)
    {
        const PxTransform far(PxVec3(10,10,10));
        other=mode>=6?static_cast<PxRigidActor*>(sdk.createRigidStatic(far)):
                      static_cast<PxRigidActor*>(sdk.createRigidDynamic(far));
        auto* m=sdk.createMaterial(.25f,.125f,0);
        ok=m && other && PxRigidActorExt::createExclusiveShape(*other,PxSphereGeometry(.125f),*m) && scene->addActor(*other);
        PX_RELEASE(m);
    }
    auto* target=other?other:body;
    auto* mask=ok?makeMask(sdk,*actor,*target,mode&1):nullptr;
    auto* duplicate=ok && mode/2==1?makeMask(sdk,*actor,*target,1-(mode&1)):nullptr;
    ok=ok && mask && (mode/2!=1 || duplicate);
    if(ok)
    {
        PxActor *a=nullptr,*b=nullptr;
        mask->getActors(a,b);
        ok=(mode&1?b:a)==actor && (mode&1?a:b)==target;
    }
#ifdef TEST_CUDA
    // cloth_heightfieldContactGenLaunch has no element-filter parameters.
    // Moving the shape away preserves both contact distances. Toggling
    // eSIMULATION_SHAPE on 5.9.1 zeroes the restored shape distance.
    PxShape* field=nullptr;
    PxTransform pose(PxIdentity);
    if(diagnostic && ok)
    {
        ok=body->getShapes(&field,1)==1;
        if(ok)
        {
            pose=field->getLocalPose();
            field->setLocalPose(PxTransform(PxVec3(10.f,0,0))*pose);
        }
    }
#else
    PX_UNUSED(diagnostic);
#endif
    for(PxU32 f=0;ok && f<8;++f)
    {
        if(mode/2==1 && f==2) PX_RELEASE(mask);
        if(f==5) PX_RELEASE(duplicate);
#ifdef TEST_CUDA
        if(field && mode/2==1 && f==5) field->setLocalPose(pose);
#endif
        if(!dynamic)
        {
            const float t=float(f+1);
            PxTransform goal=start;
            goal.p+=PxVec3(.001953125f,.0009765625f,.001953125f)*t;
            body->setKinematicTarget(goal);
        }
        if(!scene->simulate(1.f/64.f)) { ok=false; break; }
        ok=scene->fetchResults(true) && transfer(actor,state,false);
        if(!ok) break;
        auto b=actor->getWorldBounds(1.f);
        auto x=body->getGlobalPose();
        auto v=body->getLinearVelocity(),w=body->getAngularVelocity();
        float record[57]={};
        std::memcpy(record,state,sizeof(state));
        const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                             actor->getWakeCounter(),actor->isSleeping()?1.f:0.f,x.p.x,x.p.y,x.p.z,x.q.x,x.q.y,x.q.z,x.q.w,
                             v.x,v.y,v.z,w.x,w.y,w.z};
        std::memcpy(record+36,stats,sizeof(stats));
        ok=b.isValid() && !b.isEmpty() && result.check(kind,mode,f,record,57);
    }
#ifndef TEST_CUDA
    if(ok && kind==6 && mask)
    {
        auto endpoints=[&]() {
            PxActor *a=nullptr,*b=nullptr;
            mask->getActors(a,b);
            return (mode&1?b:a)==actor && (mode&1?a:b)==(mode>=4?other:body);
        };
        auto step=[&]() { return scene->simulate(1.f/64.f) && scene->fetchResults(true); };
        scene->removeActor(*target);
        ok=endpoints() && step() && scene->addActor(*target) && endpoints() && step();
        if(mode&1) { PX_RELEASE(actor); }
        else if(mode>=4) { PX_RELEASE(other); }
        else { PX_RELEASE(body); }
        ok=ok && endpoints();
        PX_RELEASE(actor);
        PX_RELEASE(other);
        PX_RELEASE(body);
        ok=ok && endpoints();
    }
#endif
    PX_RELEASE(mask);
    PX_RELEASE(duplicate);
    PX_RELEASE(other);
    PX_RELEASE(actor);
    PX_RELEASE(body);
    PX_RELEASE(scene);
    return ok;
}
}
int main(int argc,char** argv)
{
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    if(argc!=2) return 1;
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
    const char* access="wbx";
#else
    if(!regressionDevice::parse(argc,argv,2)) return 1;
    const char* access="rb";
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
#ifdef TEST_CUDA
    auto* gpu=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
#else
    regressionDevice::config.enableValidation=true;
    auto* gpu=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(gpu) regressionDevice::report(*gpu);
#endif
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    FILE* file=nullptr;
    bool ok=sdk && gpu && cpu && !fopen_s(&file,argv[1],access);
    Result result;
    result.file=file;
    const PxU32 kinds[]={3,6,10,15,22,31,34,42};
    for(PxU32 dynamic=0;ok && dynamic<2;++dynamic)
    {
        for(PxU32 kind:kinds)
        {
            if(dynamic && (kind==3 || kind==31 || kind==34)) continue;
            const PxU32 prior=result.over;
            const float oldPeak=result.peak;
            result.peak=0;
            for(PxU32 mode=0;ok && mode<8;++mode)
            {
                ok=run(*sdk,*gpu,*cpu,mode,kind,result,dynamic!=0);
                if(!ok) std::printf("failed dynamic=%u kind=%u mode=%u\n",dynamic,kind,mode);
            }
            std::printf("dynamic=%u kind=%u over=%u max=%.9g\n",dynamic,kind,result.over-prior,result.peak);
            result.peak=PxMax(oldPeak,result.peak);
            if(!ok) break;
        }
    }
    Result diagnostic;
    diagnostic.file=file;
    for(PxU32 mode=0;ok && mode<4;++mode)
        ok=run(*sdk,*gpu,*cpu,mode,34,diagnostic,false,true);
    std::printf("heightfield shape suppression values=%u over=%u max=%.9g\n",
                diagnostic.total,diagnostic.over,diagnostic.peak);
#ifndef TEST_CUDA
    if(ok) ok=std::fgetc(file)==EOF && !std::ferror(file);
#endif
    if(file && std::fclose(file)) ok=false;
    PX_RELEASE(cpu);
    PX_RELEASE(gpu);
    PX_RELEASE(sdk);
    foundation->release();
    std::printf("surface-rigid-filter values=%u over=%u max=%.9g\n",result.total,result.over,result.peak);
    if(!ok || result.total!=13*8*8*57 || diagnostic.total!=4*8*57) return 1;
    return result.over || diagnostic.over?2:0;
}
