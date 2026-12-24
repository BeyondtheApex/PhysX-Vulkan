// SPDX-License-Identifier: Apache-2.0
// Public API single-mode probe for net and boxnet 110. The only
// simulation option is a one-frame element filter. Keep both controls.
#include <PxPhysicsAPI.h>
#include <cstdio>
#include <cstring>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include <PxVulkanDeformableSurface.h>
#include "RegressionDevice.h"
#endif

using namespace physx;
#include "SurfacePinCases.h"

namespace
{
#ifdef TEST_CUDA
struct Hook : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
using Context=PxCudaContextManager;
#else
using Context=PxVulkanContext;
#endif

bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 kind,bool filtered,FILE* out)
{
    const PxU32 mode=110,n=25;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    setupPinnedSurfaceScene(desc,mode,kind);
    PxVec4 state[3*n];
#ifdef TEST_CUDA
    desc.cudaContextManager=&gpu;
    auto* scene=sdk.createScene(desc);
    auto* actor=sdk.createDeformableSurface(gpu);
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
    auto* scene=PxCreateVulkanScene(sdk,desc,gpu);
    auto* actor=PxCreateVulkanDeformableSurface(sdk,gpu);
    PxVulkanSurfaceHostData data={state,state+n,state+2*n,n};
    auto transfer=[&](bool upload){
        using F=PxDeformableSurfaceDataFlag;
        return upload?PxUploadVulkanSurfaceData(*actor,data,F::eALL):PxDownloadVulkanSurfaceData(*actor,data,F::eALL);
    };
#endif
    bool ok=scene && actor && setupPinnedSurface(sdk,*actor,*scene,mode,state,kind) && transfer(true);
    auto* rigid=ok?addSurfaceObstacle(sdk,*scene,mode,kind):nullptr;
    auto* link=rigid?anchorSurface(sdk,*actor,mode,nullptr):nullptr;
    ok=ok && link;
    PxDeformableElementFilter* mask=nullptr;
    for(PxU32 f=0;ok && f<pinFrames;++f)
    {
        if(filtered && f==1)
        {
            PxDeformableElementFilterData d;
            d.actor[0]=actor;
            d.actor[1]=rigid;
            const PxU32 count=1,triangle=1;
            d.groupElementCounts[0]={&count,sizeof(count),1};
            d.groupElementIndices[0]={&triangle,sizeof(triangle),1};
            mask=sdk.createDeformableElementFilter(d);
            if(!mask) { ok=false; break; }
        }
        if(f==2) PX_RELEASE(mask);
        if(f==5) scene->removeActor(*rigid);
        if(f==9 && !scene->addActor(*rigid)) { ok=false; break; }
        PxU32 error=0;
        ok=scene->simulate(1.f/64.f) && scene->fetchResults(true,&error) && !error && transfer(false);
        if(!ok) break;
        for(const PxVec4& v:state) if(!v.isFinite()) ok=false;
        const auto b=actor->getWorldBounds(1.f);
        const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                             actor->getWakeCounter(),actor->isSleeping()?1.f:0.f};
        ok=ok && !b.isEmpty() && b.isValid() &&
            std::fwrite(state,sizeof(state),1,out)==1 && std::fwrite(stats,sizeof(stats),1,out)==1;
    }
    PX_RELEASE(mask);
    PX_RELEASE(link);
    PX_RELEASE(actor);
    PX_RELEASE(rigid);
    PX_RELEASE(scene);
    return ok;
}
}

int main(int argc,char** argv)
{
#ifdef TEST_CUDA
    if(argc!=4) return 1;
#else
    if(!regressionDevice::parse(argc,argv,4)) return 1;
#endif
    if(std::strcmp(argv[2],"raw") && std::strcmp(argv[2],"filter")) return 1;
    if(std::strcmp(argv[3],"net") && std::strcmp(argv[3],"boxnet")) return 1;
    const PxU32 kind=surfaceScenario(!std::strcmp(argv[3],"net")?7u:17u);
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback error;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,error);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
#ifdef TEST_CUDA
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    const bool valid=context && context->contextIsValid();
#else
    regressionDevice::config.enableValidation=true;
    auto* context=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(context) regressionDevice::report(*context);
    const bool valid=context!=nullptr;
#endif
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    FILE* out=nullptr;
    bool ok=physics && valid && cpu && !fopen_s(&out,argv[1],"wbx") &&
            run(*physics,*context,*cpu,kind,!std::strcmp(argv[2],"filter"),out);
    if(out && std::fclose(out)) ok=false;
    PX_RELEASE(cpu);
    if(physics) physics->release();
    if(context) context->release();
    foundation->release();
    return ok?0:2;
}
