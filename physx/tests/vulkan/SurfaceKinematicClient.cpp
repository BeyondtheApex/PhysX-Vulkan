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
    auto transfer=[&](bool upload){
        gpu.acquireContext();
        auto* ctx=gpu.getCudaContext();
        PxVec4* fields[]={actor->getPositionInvMassBufferD(),actor->getVelocityBufferD(),actor->getRestPositionBufferD()};
        bool valid=true;
        for(PxU32 i=0;i<3;++i)
        {
            CUdeviceptr device=reinterpret_cast<CUdeviceptr>(fields[i]);
            PxVec4* host=state+i*n;
            valid&=(upload?ctx->memcpyHtoD(device,host,16*n):ctx->memcpyDtoH(host,device,16*n))==0;
        }
        gpu.releaseContext();
        if(upload && valid) actor->markDirty(PxDeformableSurfaceDataFlag::eALL);
        return valid;
    };
#else
    PxVulkanSurfaceHostData data={state,state+n,state+2*n,n};
    auto transfer=[&](bool upload){
        return upload?PxUploadVulkanSurfaceData(*actor,data,PxDeformableSurfaceDataFlag::eALL):
                      PxDownloadVulkanSurfaceData(*actor,data,PxDeformableSurfaceDataFlag::eALL);
    };
#endif
    auto addSurface=[&](){ return setupPinnedSurface(sdk,*actor,*scene,mode|8u,state,kind) && transfer(true); };
    if(!rigidFirst) ok=ok && addSurface();
    // Use exactly the static test geometry, offsets and material on a moving actor.
    auto* source=ok?addSurfaceObstacle(sdk,*scene,mode|8u,kind):nullptr;
    PxShape* shape=nullptr;
    PxMaterial* material=nullptr;
    ok=source && source->getShapes(&shape,1)==1 && shape->getMaterials(&material,1)==1;
    PxTransform start=ok?source->getGlobalPose():PxTransform(PxIdentity);
    auto* body=ok?sdk.createRigidDynamic(start):nullptr;
    if(body)
    {
        body->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        auto* copy=PxRigidActorExt::createExclusiveShape(*body,shape->getGeometry(),*material);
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
    for(PxU32 f=0;ok && f<pinFrames;++f)
    {
        if((mode&8) && f==6) scene->removeActor(*body);
        if((mode&8) && f==9 && !scene->addActor(*body)) { ok=false; break; }
        if(body->getScene() && (f<4 || f>=9))
        {
            float t=float(f<4?f+1:16-f);
            PxTransform goal=start;
            goal.p+=PxVec3(.001953125f,.0009765625f,.001953125f)*t;
            if(mode&2) goal.q=PxQuat(t*.00390625f,PxVec3(1,0,0))*start.q;
            body->setKinematicTarget(goal);
        }
        scene->simulate(1.f/64.f);
        ok=scene->fetchResults(true) && transfer(false);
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
    const PxU32 cases[]={3,6,10,15,22,31,34,42};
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
        std::printf("Kinematic shape %u %u/%u above 1e-5 max %.9g\n",kind,result.over,result.total,result.peak);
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
    std::printf("Kinematic surface %u/%u above 1e-5\n",over,total);
#ifdef TEST_CUDA
    if(!ok || total!=(reproduce?14592u:116736u)) return 1;
#else
    if(!ok || total!=131328) return 1;
#endif
    return over?2:0;
}
