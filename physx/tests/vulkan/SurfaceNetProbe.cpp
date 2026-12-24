// SPDX-License-Identifier: Apache-2.0
// Public net probes. raw/filter retain mode 110. A numeric list selects
// unmodified public cases, used for independent contact-order controls.
#include <PxPhysicsAPI.h>
#include <charconv>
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

bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 index,PxU32 mode,bool filtered,FILE* out)
{
    const PxU32 n=25,kind=surfaceScenario(index);
    const bool masked=index==14 || index==19 || index==27 || index==38 || index==39 || index==45;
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
    auto* mask=rigid && masked?filterSurface(sdk,*actor,*rigid,mode,true,false):nullptr;
    auto* extra=rigid && masked && (mode&64)?filterSurface(sdk,*actor,*rigid,mode,true,true):nullptr;
    const bool attached=!masked && (mode&64);
    auto* link=rigid && attached?anchorSurface(sdk,*actor,mode,nullptr):nullptr;
    ok=ok && rigid && (!masked || (mask && (!(mode&64) || extra))) && (!attached || link);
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
        if(filtered && f==2) PX_RELEASE(mask);
        if(masked && (mode&8) && f==4) PX_RELEASE(mask);
        if(masked && f==11) PX_RELEASE(extra);
        if((mode&32) && f==5) scene->removeActor(*rigid);
        if((mode&32) && f==9 && !scene->addActor(*rigid)) { ok=false; break; }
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
    PX_RELEASE(extra);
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
    const bool filtered=!std::strcmp(argv[2],"filter");
    PxU32 modes[pinModes],count=0;
    if(filtered || !std::strcmp(argv[2],"raw")) modes[count++]=110;
    else
    {
        const char* text=argv[2];
        const char* end=text+std::strlen(text);
        for(;;)
        {
            if(count>=pinModes) return 1;
            const auto result=std::from_chars(text,end,modes[count]);
            if(result.ec!=std::errc{} || modes[count]>=pinModes) return 1;
            ++count;
            if(result.ptr==end) break;
            if(*result.ptr!=',') return 1;
            text=result.ptr+1;
        }
    }
    const PxU32 index=!std::strcmp(argv[3],"net")?7u:!std::strcmp(argv[3],"boxnet")?17u:
                      !std::strcmp(argv[3],"hullnet")?25u:!std::strcmp(argv[3],"tilesnet")?33u:
                      !std::strcmp(argv[3],"heightnet")?35u:!std::strcmp(argv[3],"masktilesnet")?38u:
                      !std::strcmp(argv[3],"maskheightnet")?39u:!std::strcmp(argv[3],"masknet")?14u:
                      !std::strcmp(argv[3],"maskboxnet")?19u:!std::strcmp(argv[3],"maskhullnet")?27u:
                      !std::strcmp(argv[3],"fieldnet")?43u:!std::strcmp(argv[3],"maskfieldnet")?45u:0u;
    if(!index || (filtered && index!=7 && index!=17)) return 1;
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
    bool ok=physics && valid && cpu && !fopen_s(&out,argv[1],"wbx");
    for(PxU32 i=0;ok && i<count;++i) ok=run(*physics,*context,*cpu,index,modes[i],filtered,out);
    if(out && std::fclose(out)) ok=false;
    PX_RELEASE(cpu);
    if(physics) physics->release();
    if(context) context->release();
    foundation->release();
    return ok?0:2;
}
