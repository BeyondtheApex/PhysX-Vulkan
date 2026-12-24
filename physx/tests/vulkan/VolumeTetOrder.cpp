// SPDX-License-Identifier: Apache-2.0
// Two-body, one-tetrahedron-per-body attachment and contact diagnostic.
#include <PxPhysicsAPI.h>
#include <extensions/PxDeformableVolumeExt.h>
#include <charconv>
#include <cstdio>
#include <cstring>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include <PxVulkanDeformableVolume.h>
#include "RegressionDevice.h"
#endif
using namespace physx;
#include "VolumePartners.h"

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

struct Actor
{
    PxDeformableVolume* body=nullptr;
    PxDeformableVolumeMesh* asset=nullptr;
    PxVec4 *p=nullptr,*v=nullptr,*c=nullptr,*r=nullptr;
    PxCudaContextManager* cuda=nullptr;
    ~Actor()
    {
#ifdef TEST_CUDA
        if(p) PX_EXT_PINNED_MEMORY_FREE(*cuda,p);
        if(v) PX_EXT_PINNED_MEMORY_FREE(*cuda,v);
        if(c) PX_EXT_PINNED_MEMORY_FREE(*cuda,c);
        if(r) PX_EXT_PINNED_MEMORY_FREE(*cuda,r);
#else
        PxFreeVulkanVolumeHostMirror(p,v,c,r);
#endif
        PX_RELEASE(body);
        PX_RELEASE(asset);
    }
    bool sample(FILE* file)
    {
#ifdef TEST_CUDA
        cuda->acquireContext();
        auto* driver=cuda->getCudaContext();
        auto copy=[&](PxVec4* dst,PxVec4* src){
            return driver->memcpyDtoH(dst,reinterpret_cast<CUdeviceptr>(src),64)==0;
        };
        bool ok=copy(p,body->getSimPositionInvMassBufferD()) && copy(v,body->getSimVelocityBufferD()) &&
                copy(c,body->getPositionInvMassBufferD()) && copy(r,body->getRestPositionBufferD());
        cuda->releaseContext();
        if(!ok) return false;
#else
        const PxVulkanVolumeHostData view={p,v,c,r,4,4};
        if(!PxDownloadVulkanVolumeData(*body,view,PxDeformableVolumeDataFlag::eALL)) return false;
#endif
        const auto b=body->getWorldBounds(1.f);
        if(b.isEmpty() || !b.isValid()) return false;
        for(auto* values:{p,v,c,r}) if(std::fwrite(values,64,1,file)!=1) return false;
        const float extra[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                             body->getWakeCounter(),float(body->isSleeping())};
        return std::fwrite(extra,sizeof(extra),1,file)==1;
    }
};

bool test(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,PxU32 mode,FILE* file)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.gravity=PxVec3(0,-9.8125f,0);
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=PxSolverType::eTGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    struct Owner { PxScene* scene; ~Owner(){ PX_RELEASE(scene); } };
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    Owner world{sdk.createScene(desc)};
#else
    Owner world{PxCreateVulkanScene(sdk,desc,context)};
#endif
    if(!world.scene) return false;
    Actor actors[2];
    for(PxU32 i=0;i<2;++i)
    {
        auto& a=actors[i];
#ifdef TEST_CUDA
        a.cuda=&context;
        a.body=sdk.createDeformableVolume(context);
#else
        a.body=PxCreateVulkanDeformableVolume(sdk,context);
#endif
        if(!a.body || !attachPartner(sdk,*world.scene,*a.body,i,mode,a.asset)) return false;
        a.body->setSolverIterationCounts(i?5:10,2);
        a.body->getShape()->setSimulationFilterData(PxFilterData(0,0,1,0));
        PxDeformableVolumeExt::allocateAndInitializeHostMirror(*a.body,a.cuda,a.p,a.v,a.c,a.r);
        if(!a.p || !a.v || !a.c || !a.r) return false;
        initializePartner(*a.body,i,mode%16,a.p,a.v,a.c,a.r);
    }
    struct Link { PxDeformableAttachment* item; ~Link(){ PX_RELEASE(item); } };
    Link link{attachVolumes(sdk,*actors[0].body,*actors[1].body,mode)};
    if(!link.item) return false;
    for(PxU32 f=0;f<32;++f)
    {
        if(f==20) PX_RELEASE(link.item);
        PxU32 status=0;
        if(!world.scene->simulate(1.f/128.f) || !world.scene->fetchResults(true,&status) || status) return false;
        for(auto& a:actors) if(!a.sample(file)) return false;
    }
    return true;
}
}

int main(int argc,char** argv)
{
#ifdef TEST_CUDA
    if(argc!=3) return 1;
#else
    if(!regressionDevice::parse(argc,argv,3)) return 1;
#endif
    PxU32 mode=0;
    const char* end=argv[2]+std::strlen(argv[2]);
    const auto parsed=std::from_chars(argv[2],end,mode);
    if(parsed.ec!=std::errc() || parsed.ptr!=end || (mode!=77 && mode!=93)) return 1;
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* base=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!base) return 1;
#ifdef TEST_CUDA
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*base,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* ctx=PxCreateCudaContextManager(*base,PxCudaContextManagerDesc());
    bool ok=ctx && ctx->contextIsValid();
#else
    regressionDevice::config.enableValidation=true;
    auto* ctx=PxCreateVulkanContext(*base,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    bool ok=ctx!=nullptr;
#endif
    FILE* file=nullptr;
    ok=ok && sdk && cpu && !fopen_s(&file,argv[1],"wbx") && test(*sdk,*ctx,*cpu,mode,file);
    if(file && std::fclose(file)) ok=false;
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    base->release();
    return ok?0:1;
}
