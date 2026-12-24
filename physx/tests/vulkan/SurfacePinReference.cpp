// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>

#include <cstdio>
#include <cstring>
using namespace physx;
#include "SurfacePinCases.h"
namespace {
struct Hook : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
bool run(PxPhysics& sdk,PxCudaContextManager& gpu,PxCpuDispatcher& cpu,PxU32 mode,PxU32 kind,FILE* out)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.cudaContextManager=&gpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    setupPinnedSurfaceScene(desc,mode,kind);
    auto* scene=sdk.createScene(desc);
    auto* actor=sdk.createDeformableSurface(gpu);
    PxVec4 state[9];
    bool ok=scene && actor && setupPinnedSurface(sdk,*actor,*scene,mode,state,kind);
    const PxU32 n=3;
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
    const bool plane=kind>=3;
    PxRigidStatic* rigid=nullptr;
    if(plane && ok)
    {
        rigid=addSurfacePlanes(sdk,*scene,mode,kind==4);
        ok=rigid!=nullptr;
    }
    else if(kind)
    {
        rigid=sdk.createRigidStatic(kind==2?pinStaticPose(false):PxTransform(PxIdentity));
        ok=ok && rigid && scene->addActor(*rigid);
    }
    const bool attached=!plane || (mode&64);
    auto* link=ok && attached?anchorSurface(sdk,*actor,mode,plane?nullptr:rigid):nullptr;
    ok=ok && (!attached || link);
    for(PxU32 f=0;ok && f<pinFrames;++f)
    {
        if(kind==2 && f==2) rigid->setGlobalPose(pinStaticPose(true));
        if(!plane && f==4 && (mode&32)) link->updatePose(PxTransform(PxVec3(0,.00390625f,0)));
        if(!plane && f==8 && (mode&64)) PX_RELEASE(link);
        scene->simulate(1.f/64.f);
        ok=scene->fetchResults(true) && transfer(false);
        if(!ok) break;
        for(PxU32 i=0;i<3*n;++i) if(!state[i].isFinite()) ok=false;
        const auto b=actor->getWorldBounds(1.f);
        const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                             actor->getWakeCounter(),actor->isSleeping()?1.f:0.f};
        ok=ok && !b.isEmpty() && b.isValid() && std::fwrite(state,48*n,1,out)==1 && std::fwrite(stats,sizeof(stats),1,out)==1;
    }
    PX_RELEASE(link);
    PX_RELEASE(actor);
    PX_RELEASE(rigid);
    PX_RELEASE(scene);
    if(!ok) std::printf("failed mode %u\n",mode);
    return ok;
}
}
int main(int argc,char** argv)
{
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
    bool ok=physics && context && context->contextIsValid() && cpu && argc==3 && argv[2][0]>='0' &&
            argv[2][0]<='4' && !argv[2][1] && !fopen_s(&out,argv[1],"wb");
    for(PxU32 i=0;ok && i<pinModes;++i) ok=run(*physics,*context,*cpu,i,PxU32(argv[2][0]-'0'),out);
    if(out && std::fclose(out)) ok=false;
    if(cpu) cpu->release();
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}
