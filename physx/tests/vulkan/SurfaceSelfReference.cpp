// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>

#include <charconv>
#include <cstdio>
#include <cstring>
using namespace physx;
#include "SurfaceSelfCases.h"
namespace {
struct Hook : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
bool run(PxPhysics& sdk,PxCudaContextManager& gpu,PxCpuDispatcher& cpu,PxU32 mode,FILE* out,PxU32 side,bool masked,bool control,bool reset)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.cudaContextManager=&gpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    setupSelfScene(desc,mode);
    auto* scene=sdk.createScene(desc);
    auto* actor=sdk.createDeformableSurface(gpu);
    PxVec4 state[384];
    bool ok=scene && actor && setupSelf(sdk,*actor,*scene,mode,state,side);
    const PxU32 n=side?2*side*side:6;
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
    ok=ok && transfer(true);
    auto* mask=ok && masked?maskSelf(sdk,*actor,mode):nullptr;
    ok=ok && (!masked || mask);
    if(ok && control) actor->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
    for(PxU32 f=0;ok && f<selfFrames;++f)
    {
        if(f==5 && (mode&4))
        {
            PX_RELEASE(mask);
            if(control)
            {
                actor->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,false);
                // Adaptive TGS may keep the empty contact list on a flag
                // change. Record a second control with fresh contact history.
                if(reset && (mode&9)==1)
                {
                    scene->removeActor(*actor);
                    ok=scene->addActor(*actor) && transfer(true);
                    if(!ok) break;
                }
            }
        }
        ok=scene->simulate(1.f/64.f) && scene->fetchResults(true) && transfer(false);
        if(!ok) break;
        for(PxU32 i=0;i<3*n;++i) if(!state[i].isFinite()) ok=false;
        const auto b=actor->getWorldBounds(1.f);
        const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                             actor->getWakeCounter(),actor->isSleeping()?1.f:0.f};
        ok=ok && !b.isEmpty() && b.isValid() && std::fwrite(state,48*n,1,out)==1 && std::fwrite(stats,sizeof(stats),1,out)==1;
    }
    PX_RELEASE(mask);
    PX_RELEASE(actor);
    PX_RELEASE(scene);
    if(!ok) std::printf("failed mode %u\n",mode);
    return ok;
}
}
int main(int argc,char** argv)
{
    PxU32 first=0,end=selfModes;
    if(argc==4)
    {
        // Optional single-mode capture for the independent reduction probe.
        const char* last=argv[3]+std::strlen(argv[3]);
        const auto result=std::from_chars(argv[3],last,first);
        if(result.ec!=std::errc() || result.ptr!=last || first>=selfModes) return 1;
        end=first+1;
    }
    else if(argc!=3) return 1;
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback error;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,error);
    if(!foundation) return 1;
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    FILE* out=nullptr;
    const char* kind=argv[2];
    const PxU32 side=!std::strcmp(kind,"grid")?3:(!std::strcmp(kind,"layers")?8:0);
    const bool reset=!std::strcmp(kind,"maskreset");
    const bool masked=!std::strcmp(kind,"maskself"),control=reset || !std::strcmp(kind,"maskcontrol");
    bool ok=physics && context && context->contextIsValid() && cpu && (side || masked || control || !std::strcmp(kind,"pair")) &&
            !fopen_s(&out,argv[1],"wb");
    for(PxU32 i=first;ok && i<end;++i) ok=run(*physics,*context,*cpu,i,out,side,masked,control,reset);
    if(out && std::fclose(out)) ok=false;
    if(cpu) cpu->release();
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}
