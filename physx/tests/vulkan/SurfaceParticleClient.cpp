// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#else
#include <PxVulkanDeformableSurface.h>
#include <PxVulkanParticleBuffer.h>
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
#ifdef TEST_FEM_SLEEP
constexpr PxU32 count=2,modes=8,frames=16;
#else
constexpr PxU32 count=2,modes=64,frames=8;
#endif
#ifdef TEST_DYNAMIC
constexpr PxU32 frameWidth=76;
#else
constexpr PxU32 frameWidth=60;
#endif
#include "InstalledClient/ParticleIO.h"
struct World
{
    PxScene* scene;
    PxDeformableSurface* actor;
    PxPBDParticleSystem* system;
#ifdef TEST_CUDA
    PxParticleBuffer* user;
#else
    PxVulkanParticleBuffer* user;
#endif
    PxPBDMaterial* material;
    PxRigidDynamic* ball=nullptr;
    ~World() { PX_RELEASE(ball); PX_RELEASE(actor); PX_RELEASE(system); PX_RELEASE(user); PX_RELEASE(material); PX_RELEASE(scene); }
};
struct Results
{
    PxU32 checked=0,over=0;
    float maximum=0;
    bool sample(FILE* file,PxU32 mode,PxU32 frame,const PxVec4* state,const Particles& data,const World& world)
    {
        const auto b=world.actor->getWorldBounds(1.f);
        if(b.isEmpty() || !b.isValid()) return false;
        const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
            world.actor->getWakeCounter(),float(world.actor->isSleeping())};
        float record[frameWidth];
        static_assert(60*sizeof(float)==(9+2*count)*sizeof(PxVec4)+sizeof(stats),"Frame layout");
        std::memcpy(record,state,9*sizeof(PxVec4));
        std::memcpy(record+36,data.position,sizeof(data.position));
        std::memcpy(record+44,data.velocity,sizeof(data.velocity));
        std::memcpy(record+52,stats,sizeof(stats));
#ifdef TEST_DYNAMIC
        const auto pose=world.ball->getGlobalPose();
        const PxVec4 motion[]={PxVec4(pose.p,float(world.ball->isSleeping())),PxVec4(pose.q.x,pose.q.y,pose.q.z,pose.q.w),
                               PxVec4(world.ball->getLinearVelocity(),0),PxVec4(world.ball->getAngularVelocity(),0)};
        std::memcpy(record+60,motion,sizeof(motion));
#endif
        for(float x:record) if(!PxIsFinite(x)) return false;
        checked+=frameWidth;
#ifdef TEST_CUDA
        PX_UNUSED(mode);
        PX_UNUSED(frame);
        return std::fwrite(record,sizeof(record),1,file)==1;
#else
        float reference[frameWidth];
        if(std::fread(reference,sizeof(reference),1,file)!=1) return false;
        for(PxU32 i=0;i<frameWidth;++i)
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


bool run(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,FILE* file,PxU32 scenario,Results& results)
{
#ifdef TEST_FEM_SLEEP
    // Keep the initial motion, material and geometry fixed in filter controls.
    const PxU32 mode=scenario&3;
#else
    const PxU32 mode=scenario;
#endif
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=floorFilter;
    setupPinnedSurfaceScene(desc,mode,6);
#ifdef TEST_FEM_SLEEP
    desc.gravity=PxVec3(0.f);
#endif
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    World world{sdk.createScene(desc),sdk.createDeformableSurface(context),sdk.createPBDParticleSystem(context),
                sdk.createParticleBuffer(count+1,&context),nullptr};
#else
    World world{PxCreateVulkanScene(sdk,desc,context),PxCreateVulkanDeformableSurface(sdk,context),
                PxCreateVulkanPBDParticleSystem(sdk,context),PxCreateVulkanParticleBuffer(sdk,count+1,context),nullptr};
#endif
    PxVec4 state[9];
    world.material=sdk.createPBDMaterial(mode&4?.2f:0.f,0,0,.1f,0,0,0,0,0);
    if(!world.actor || !world.scene || !world.system || !world.user || !world.material ||
       !setupPinnedSurface(sdk,*world.actor,*world.scene,mode,state,6)) return false;
#ifdef TEST_FEM_SLEEP
    auto& surface=*world.actor;
    surface.setSleepThreshold(.25f);
    surface.setSettlingThreshold(.25f);
    surface.setSettlingDamping(0.f);
    surface.setWakeCounter(.03125f);
    for(PxU32 i=0;i<3;++i) state[i+3]=PxVec4(.015625f,0,0,0);
    if(scenario&4) world.system->setSimulationFilterData(PxFilterData(0,0,1,0));
#endif
    if(!transfer(context,*world.actor,state,true)) return false;
    auto& system=*world.system;
    if(mode&32) system.setSimulationFilterData(PxFilterData(0,0,1,0));
    if(!world.scene->addActor(system)) return false;
    system.setSolverIterationCounts(4,1);
    system.setContactOffset(.125f);
    system.setRestOffset(.0625f);
    system.setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,true);
    Particles data={};
    data.phase[0]=data.phase[1]=system.createPhase(world.material,{});
    data.position[0]=PxVec4(.25f,.25f,mode&2?-.08203125f:.08203125f,1);
    data.position[1]=PxVec4(.625f,.25f,mode&8?.0859375f:1.f,.5f);
    data.velocity[0]=PxVec4(mode&4?-.25f:0,0,mode&2?.25f:-.25f,0);
    data.velocity[1]=PxVec4(0,0,-.125f,0);
#ifdef TEST_FEM_SLEEP
    data.position[0].z=2.f;
    data.position[1].z=3.f;
#endif
    auto& user=*world.user;
    if(!transfer(context,user,data,true)) return false;
    user.setNbActiveParticles(count);
    user.raiseFlags(PxParticleBufferFlag::eALL);
    system.addParticleBuffer(&user);
#ifdef TEST_DYNAMIC
    const float side=(mode&2)?-1.f:1.f;
    world.ball=sdk.createRigidDynamic(PxTransform(PxVec3(.25f,.25f,side*(mode&16?.3046875f:.24609375f))));
    auto* mat=sdk.createMaterial(.125f,.0625f,0);
    auto* shape=mat && world.ball?PxRigidActorExt::createExclusiveShape(*world.ball,PxSphereGeometry(.25f),*mat):nullptr;
    PX_RELEASE(mat);
    if(!shape) return false;
    world.ball->setMass(2);
    world.ball->setMassSpaceInertiaTensor(PxVec3(.5f));
    world.ball->setLinearVelocity(PxVec3(.03125f,0,-.125f*side));
    world.ball->setSolverIterationCounts(mode&8?6:4,1);
    if(!world.scene->addActor(*world.ball)) return false;
#endif
    for(PxU32 frame=0;frame<frames;++frame)
    {
#ifdef TEST_FEM_SLEEP
        if(frame==7 && (mode&2))
        {
            data.position[0].z=-.08203125f;
            if(!transfer(context,user,data,true)) return false;
            user.raiseFlags(PxParticleBufferFlag::eALL);
        }
        if(frame==8) world.scene->setGravity(PxVec3(0,-2.f,0));
        if(frame==12) surface.setWakeCounter(.4f);
#endif
        PxU32 error=0;
        if(!world.scene->simulate(1.f/64.f) || !world.scene->fetchResults(true,&error) || error) return false;
        world.scene->fetchResultsParticleSystem();
        if(!transfer(context,*world.actor,state,false) || !transfer(context,user,data,false) ||
           !results.sample(file,scenario,frame,state,data,world)) return false;
    }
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
#if defined(TEST_DYNAMIC) && !defined(TEST_CUDA)
    // New allocations deliberately contain the deformable-surface bit.
    // A particle shape must never inherit it from its backing storage.
    struct PatternAllocator final : PxAllocatorCallback
    {
        PxDefaultAllocator base;
        void* allocate(size_t n,const char* type,const char* file,int line) override
        {
            void* ptr=base.allocate(n,type,file,line);
            if(ptr) std::memset(ptr,0xcd,n);
            return ptr;
        }
        void deallocate(void* ptr) override { base.deallocate(ptr); }
    } allocator;
#else
    PxDefaultAllocator allocator;
#endif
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
    for(PxU32 mode=0;ok && mode<modes;++mode)
    {
        const PxU32 prior=results.over;
        ok=run(*sdk,*context,*cpu,file,mode,results);
        if(results.over!=prior) std::printf("mode %u over=%u\n",mode,results.over-prior);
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

    std::printf("surface-particles values=%u over=%u max=%.9g\n",results.checked,results.over,results.maximum);
    if(!ok || results.checked!=modes*frames*frameWidth) return 1;
    return results.over?2:0;
}
