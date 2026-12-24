// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#else
#include <PxVulkanDeformableSurface.h>
#include "RegressionDevice.h"
#endif
#include <cstdio>
#include <cstring>
using namespace physx;
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable:4505) // The shared header also defines static obstacle cases.
#endif
#include "SurfacePinCases.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace {
#ifdef TEST_CUDA
using Context=PxCudaContextManager;
#else
using Context=PxVulkanContext;
#endif
struct World
{
    PxScene* scene;
    PxDeformableSurface* actor;
    PxRigidDynamic* body;
    PxDeformableAttachment* pin=nullptr;
    ~World() { PX_RELEASE(pin); PX_RELEASE(actor); PX_RELEASE(body); PX_RELEASE(scene); }
};
struct Results
{
    PxU32 checked=0,over=0;
    float maximum=0;
    bool sample(FILE* file,PxU32 mode,PxU32 frame,const PxVec4* state,const World& world)
    {
        const auto b=world.actor->getWorldBounds(1.f);
        const auto pose=world.body->getGlobalPose();
        const auto v=world.body->getLinearVelocity(),w=world.body->getAngularVelocity();
        if(b.isEmpty() || !b.isValid() || !pose.isValid()) return false;
        const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
            world.actor->getWakeCounter(),float(world.actor->isSleeping()),
            pose.p.x,pose.p.y,pose.p.z,pose.q.x,pose.q.y,pose.q.z,pose.q.w,
            v.x,v.y,v.z,w.x,w.y,w.z,float(world.body->isSleeping())};
        float record[58];
        static_assert(sizeof(record)==9*sizeof(PxVec4)+sizeof(stats),"Frame layout");
        std::memcpy(record,state,9*sizeof(PxVec4));
        std::memcpy(record+36,stats,sizeof(stats));
        for(float x:record) if(!PxIsFinite(x)) return false;
        checked+=58;
#ifdef TEST_CUDA
        PX_UNUSED(mode);
        PX_UNUSED(frame);
        return std::fwrite(record,sizeof(record),1,file)==1;
#else
        float reference[58];
        if(std::fread(reference,sizeof(reference),1,file)!=1) return false;
        for(PxU32 i=0;i<58;++i)
        {
            if(!PxIsFinite(reference[i])) return false;
            const float error=PxAbs(record[i]-reference[i]);
            maximum=PxMax(maximum,error);
            if(error>1.e-5f && ++over<=10)
                std::printf("mode=%u frame=%u slot=%u got=%.9g expected=%.9g\n",mode,frame,i,record[i],reference[i]);
        }
        return true;
#endif
    }
};

bool transfer(Context& context,PxDeformableSurface& actor,PxVec4* state,bool upload)
{
    const auto all=PxDeformableSurfaceDataFlag::eALL;
#ifdef TEST_CUDA
    context.acquireContext();
    auto* cuda=context.getCudaContext();
    PxVec4* fields[]={actor.getPositionInvMassBufferD(),actor.getVelocityBufferD(),actor.getRestPositionBufferD()};
    bool ok=true;
    for(PxU32 i=0;i<3;++i)
    {
        const auto device=reinterpret_cast<CUdeviceptr>(fields[i]);
        auto* host=state+3*i;
        ok&=(upload?cuda->memcpyHtoD(device,host,48):cuda->memcpyDtoH(host,device,48))==0;
    }
    context.releaseContext();
    if(upload && ok) actor.markDirty(all);
    return ok;
#else
    PX_UNUSED(context);
    PxVulkanSurfaceHostData data={state,state+3,state+6,3};
    return upload?PxUploadVulkanSurfaceData(actor,data,all):PxDownloadVulkanSurfaceData(actor,data,all);
#endif
}

bool run(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,FILE* file,PxU32 mode,Results& results)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    setupPinnedSurfaceScene(desc,mode,1);
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    World world{sdk.createScene(desc),sdk.createDeformableSurface(context),sdk.createRigidDynamic(PxTransform(PxIdentity))};
#else
    World world{PxCreateVulkanScene(sdk,desc,context),PxCreateVulkanDeformableSurface(sdk,context),
                sdk.createRigidDynamic(PxTransform(PxIdentity))};
#endif
    PxVec4 state[9];
    if(!world.actor || !world.scene || !world.body ||
       !setupPinnedSurface(sdk,*world.actor,*world.scene,mode,state,1) ||
       !transfer(context,*world.actor,state,true)) return false;
    auto& body=*world.body;
#ifdef TEST_DYNAMIC
    body.setMass((mode&2)?.75f:2.f);
    body.setMassSpaceInertiaTensor(PxVec3(.2f,.25f,.375f));
    body.setLinearVelocity(PxVec3(.125f,.0625f,.125f));
    body.setAngularVelocity(PxVec3(.25f,0,0));
    body.setSolverIterationCounts(mode&4?6:4,mode&4?2:1);
#else
    body.setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
#endif
    if(mode&8)
    {
        auto* material=sdk.createMaterial(.25f,.25f,0);
        auto* shape=material?PxRigidActorExt::createExclusiveShape(body,PxSphereGeometry(.125f),*material):nullptr;
        PX_RELEASE(material);
        if(!shape) return false;
        shape->setLocalPose(PxTransform(mode&16?PxVec3(.25f,.25f,-.15234375f):PxVec3(2.f,0,0)));
    }
    if(mode&16) body.setCMassLocalPose(PxTransform(PxVec3(.125f,-.25f,.0625f),PxQuat(.125f,PxVec3(1,0,0))));
    if(!world.scene->addActor(body)) return false;
    world.pin=anchorSurface(sdk,*world.actor,mode,&body);
    if(!world.pin) return false;
    auto endpoints=[&](){
        PxActor *a=nullptr,*b=nullptr;
        world.pin->getActors(a,b);
        return (mode&8?b:a)==world.actor && (mode&8?a:b)==world.body;
    };
    if(!endpoints()) return false;
    for(PxU32 frame=0;frame<pinFrames;++frame)
    {
        if(frame==4 && (mode&32)) world.pin->updatePose(PxTransform(PxVec3(0,.00390625f,0)));
        if(frame==6 && (mode&64))
        {
            world.scene->removeActor(body);
            if(!world.scene->addActor(body)) return false;
        }
        if(frame==8 && (mode&64)) PX_RELEASE(world.pin);
#ifndef TEST_DYNAMIC
        if(frame<9 || frame>12)
        {
            const auto h=float(frame+1)/1024.f;
            const PxQuat q(mode&32?h:0.f,PxVec3(0,0,1));
            body.setKinematicTarget(PxTransform(PxVec3(h,-.25f*h,.5f*h),q));
        }
#endif
        if(!world.scene->simulate(1.f/64.f) || !world.scene->fetchResults(true) ||
           !transfer(context,*world.actor,state,false) ||
           !results.sample(file,mode,frame,state,world)) return false;
    }
#ifndef TEST_CUDA
    if(world.pin)
    {
        auto step=[&](){ return world.scene->simulate(1.f/64.f) && world.scene->fetchResults(true); };
        world.scene->removeActor(body);
        if(body.getScene() || !step() || !endpoints() || !world.scene->addActor(body) || !step()) return false;
        if(mode&2)
        {
            PX_RELEASE(world.body);
            if(!endpoints() || !step()) return false;
        }
        PX_RELEASE(world.actor);
        if(!endpoints()) return false;
        PX_RELEASE(world.body);
        if(!endpoints()) return false;
    }
#endif
    return true;
}
}
int main(int argc,char** argv)
{
#ifdef TEST_CUDA
    if(argc!=2) return 1;
    constexpr auto flags="wbx";
#else
    if(!regressionDevice::parse(argc,argv,2)) return 1;
    constexpr auto flags="rb";
#endif
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback error;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,error);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    struct Hook final : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=context && context->contextIsValid();
#else
    regressionDevice::config.enableValidation=true;
    auto* context=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(context) regressionDevice::report(*context);
    bool ok=context!=nullptr;
#endif
    FILE* file=nullptr;
    ok=ok && sdk && cpu && !fopen_s(&file,argv[1],flags);
    Results results;
    for(PxU32 mode=0;ok && mode<pinModes;++mode)
    {
        ok=run(*sdk,*context,*cpu,file,mode,results);
        if(!ok) std::printf("failed mode=%u\n",mode);
    }
#ifndef TEST_CUDA
    ok=ok && std::fgetc(file)==EOF && !std::ferror(file);
#endif
    if(file && std::fclose(file)) ok=false;
    if(cpu) cpu->release();
    if(context) context->release();
    if(sdk) sdk->release();
    foundation->release();
#ifdef TEST_DYNAMIC
    const char* label="dynamic";
#else
    const char* label="kinematic";
#endif
    std::printf("surface-%s-attachment values=%u over=%u max=%.9g\n",label,results.checked,results.over,results.maximum);
    if(!ok || results.checked!=118784) return 1;
    return results.over?2:0;
}
