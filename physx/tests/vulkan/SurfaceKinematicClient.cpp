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
bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,PxU32 kind,Result& result,bool rigidFirst)
{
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
    PxDeformableSurface* other=nullptr;
    PxVec4 second[3*n];
    if(!rigidFirst) ok=ok && addSurface();
    if(ok && kind==110)
    {
#ifdef TEST_CUDA
        other=sdk.createDeformableSurface(gpu);
#else
        other=PxCreateVulkanDeformableSurface(sdk,gpu);
#endif
        ok=other && setupPinnedSurface(sdk,*other,*scene,mode|8u,second,10);
        for(PxU32 i=0;ok && i<n;++i) second[i].x+=1.25f;
        ok=ok && transfer(other,second,true);
    }
    // Use the static test geometry except for the shared capsule, which spans both cloths.
    auto* source=ok?addSurfaceObstacle(sdk,*scene,mode|8u,kind%100):nullptr;
    PxShape* shape=nullptr;
    PxMaterial* material=nullptr;
    ok=source && source->getShapes(&shape,1)==1 && shape->getMaterials(&material,1)==1;
    PxTransform start=ok?source->getGlobalPose():PxTransform(PxIdentity);
    if(kind==110) start.p=PxVec3(1.125f,.25f,-.27734375f);
    auto* body=ok?sdk.createRigidDynamic(start):nullptr;
    if(body)
    {
#ifdef TEST_DYNAMIC
        body->setMass((mode&2)?.75f:2.f);
        body->setMassSpaceInertiaTensor(PxVec3(.2f,.25f,.375f));
        body->setLinearVelocity(PxVec3(.125f,.0625f,.125f));
        body->setAngularVelocity(PxVec3(.25f,0,0));
        body->setSolverIterationCounts(mode&4?6:4,mode&4?2:1);
#else
        body->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
#endif
        auto* copy=kind==110?PxRigidActorExt::createExclusiveShape(*body,PxCapsuleGeometry(.25f,1.25f),*material):
                             PxRigidActorExt::createExclusiveShape(*body,shape->getGeometry(),*material);
        if(copy)
        {
            copy->setLocalPose(shape->getLocalPose());
            copy->setContactOffset(shape->getContactOffset());
            copy->setRestOffset(shape->getRestOffset());
        }
        ok=copy!=nullptr;
        if(mode&4) body->setCMassLocalPose(PxTransform(PxVec3(.03125f,0,.015625f)));
        if(mode&8) body->setRigidDynamicLockFlags(PxRigidDynamicLockFlag::eLOCK_LINEAR_Y|PxRigidDynamicLockFlag::eLOCK_ANGULAR_X);
    }
    PX_RELEASE(source);
    ok=ok && body && scene->addActor(*body);
    if(rigidFirst) ok=ok && addSurface();
    if(ok && kind==106) body->putToSleep();
    for(PxU32 f=0;ok && f<pinFrames;++f)
    {
        if((mode&8) && f==6) scene->removeActor(*body);
        if((mode&8) && f==9 && !scene->addActor(*body)) { ok=false; break; }
#ifndef TEST_DYNAMIC
        if(body->getScene() && (f<4 || f>=9))
        {
            float t=float(f<4?f+1:16-f);
            PxTransform goal=start;
            goal.p+=PxVec3(.001953125f,.0009765625f,.001953125f)*t;
            if(mode&2) goal.q=PxQuat(t*.00390625f,PxVec3(1,0,0))*start.q;
            body->setKinematicTarget(goal);
        }
#endif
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
        if(ok && other)
        {
            ok=transfer(other,second,false);
            const auto bounds=other->getWorldBounds(1.f);
            const float extra[]={bounds.minimum.x,bounds.minimum.y,bounds.minimum.z,
                                 bounds.maximum.x,bounds.maximum.y,bounds.maximum.z,
                                 other->getWakeCounter(),other->isSleeping()?1.f:0.f};
            if(!ok || bounds.isEmpty() || !bounds.isValid()) { ok=false; break; }
            std::memcpy(record,second,sizeof(second));
            std::memcpy(record+36,extra,sizeof(extra));
            ok=result.check(kind,mode,f,record,44);
        }
    }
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
    const bool reproduce=argc==3 && !std::strcmp(argv[2],"--cloth-first-heightfield");
    if(argc!=2 && !reproduce) return 1;
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
    const char* access="wbx";
#else
    if(!regressionDevice::parse(argc,argv,2)) return 1;
    constexpr bool reproduce=false;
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
#ifdef TEST_DYNAMIC
    const PxU32 cases[]={6,10,15,22,42,106,110};
    const char* label="Dynamic";
#else
    const PxU32 cases[]={3,6,10,15,22,31,34,42};
    const char* label="Kinematic";
#endif
    PxU32 over=0,total=0;
    for(PxU32 kind:cases)
    {
#ifdef TEST_CUDA
        if(reproduce && kind!=34) continue;
#endif
        Result result;
        result.file=file;
        // Stock cloth_heightfieldContactGenLaunch assumes shapeRef1 is the heightfield.
        // Keep the faulting order reproducible in a separate CUDA process.
        const long offset=std::ftell(file);
        ok=ok && offset>=0;
        for(PxU32 mode=0;ok && mode<16;++mode)
            ok=run(*sdk,*gpu,*cpu,mode,kind,result,kind==34 && !reproduce);
#ifndef TEST_CUDA
        if(ok && kind==34)
        {
            ok=!std::fseek(file,offset,SEEK_SET);
            Result reverse;
            reverse.file=file;
            for(PxU32 mode=0;ok && mode<16;++mode) ok=run(*sdk,*gpu,*cpu,mode,kind,reverse,false);
            std::printf("Heightfield cloth first %u/%u above 1e-5 max %.9g\n",reverse.over,reverse.total,reverse.peak);
            over+=reverse.over;
            total+=reverse.total;
        }
#endif
        std::printf("%s shape %u %u/%u above 1e-5 max %.9g\n",label,kind,result.over,result.total,result.peak);
        std::fflush(stdout);
        over+=result.over;
        total+=result.total;
        if(!ok) break;
    }
#ifndef TEST_CUDA
    if(ok) ok=std::fgetc(file)==EOF && !std::ferror(file);
#endif
    if(file && std::fclose(file)) ok=false;
    PX_RELEASE(cpu);
    PX_RELEASE(gpu);
    PX_RELEASE(sdk);
    foundation->release();
    std::printf("%s surface %u/%u above 1e-5\n",label,over,total);
#ifdef TEST_DYNAMIC
    if(!ok || total!=113408) return 1;
#elif defined(TEST_CUDA)
    if(!ok || total!=(reproduce?14592u:116736u)) return 1;
#else
    if(!ok || total!=131328) return 1;
#endif
    return over?2:0;
}
