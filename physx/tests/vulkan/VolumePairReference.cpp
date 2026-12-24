// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#include <extensions/PxDeformableVolumeExt.h>
#include <cstdio>
#include <cstring>
using namespace physx;
#include "VolumePartners.h"
namespace {
struct Hook : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
struct Partner
{
    PxDeformableVolumeMesh* asset;
    PxDeformableVolume* body;
    PxVec4 *p,*v,*c,*r;
    bool write(PxCudaContextManager& gpu,FILE* out)
    {
        gpu.acquireContext();
        auto* context=gpu.getCudaContext();
        auto read=[&](PxVec4* dst,PxVec4* src){
            if(context->memcpyDtoH(dst,reinterpret_cast<CUdeviceptr>(src),64)!=0) return false;
            for(PxU32 i=0;i<4;++i) if(!dst[i].isFinite()) return false;
            return std::fwrite(dst,64,1,out)==1;
        };
        bool ok=read(p,body->getSimPositionInvMassBufferD()) && read(v,body->getSimVelocityBufferD()) &&
                read(c,body->getPositionInvMassBufferD()) && read(r,body->getRestPositionBufferD());
        gpu.releaseContext();
        auto b=body->getWorldBounds(1.f);
        float metadata[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                          body->getWakeCounter(),body->isSleeping()?1.f:0.f};
        return ok && !b.isEmpty() && b.isValid() && std::fwrite(metadata,sizeof(metadata),1,out)==1;
    }
};
bool run(PxPhysics& sdk,PxCudaContextManager& gpu,PxCpuDispatcher& dispatch,PxU32 mode,FILE* out,VolumePartner kind)
{
    const bool mixed=kind==VolumePartner::Mixed;
    const bool rigid=!mixed && kind!=VolumePartner::Volume;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.gravity=rigid?PxVec3(-9.8125f,0,0):PxVec3(0,-9.8125f,0);
    desc.cpuDispatcher=&dispatch;
    desc.cudaContextManager=&gpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    auto* scene=sdk.createScene(desc);
    if(!scene) return false;
    auto* floor=mixed?volumeGround(sdk,*scene,mode&15,VolumePartner::Plane):
                rigid?volumeGround(sdk,*scene,mode,kind):nullptr;
    auto* ball=mixed?volumeGround(sdk,*scene,mode&15,VolumePartner::Sphere):nullptr;
    if(((mixed || rigid) && !floor) || (mixed && !ball)) return false;
    const PxU32 count=rigid?1:2;
    Partner actors[2]={};
    for(PxU32 i=0;i<count;++i)
    {
        auto& a=actors[i];
        a.body=sdk.createDeformableVolume(gpu);
        if(!a.body || !attachPartner(sdk,*scene,*a.body,i,mode,a.asset)) return false;
        PxDeformableVolumeExt::allocateAndInitializeHostMirror(*a.body,&gpu,a.p,a.v,a.c,a.r);
        if(!a.p || !a.v || !a.c || !a.r) return false;
        if(rigid) initializeFloorBody(*a.body,mode,a.p,a.v,a.c,a.r);
        else initializePartner(*a.body,i,mode,a.p,a.v,a.c,a.r);
    }
    PxDeformableElementFilter* filter=nullptr;
    if(!rigid && mode>=16 && !(filter=filterPartners(sdk,*actors[0].body,*actors[1].body,mode))) return false;
    for(PxU32 f=0;f<32;++f)
    {
        if(f==4) PX_RELEASE(filter);
        PxU32 status=0;
        if(!scene->simulate(1.f/128.f) || !scene->fetchResults(true,&status) || status) return false;
        for(PxU32 i=0;i<count;++i) if(!actors[i].write(gpu,out)) return false;
        if(rigid) continue;
        if(!f || (mode>=16 && f==4)) std::printf("mode %u target %.8g tip %.8g\n",mode,actors[0].v[0].z,actors[1].v[0].z);
    }
    for(PxU32 i=0;i<count;++i)
    {
        auto& a=actors[i];
        PX_EXT_PINNED_MEMORY_FREE(gpu,a.p);
        PX_EXT_PINNED_MEMORY_FREE(gpu,a.v);
        PX_EXT_PINNED_MEMORY_FREE(gpu,a.c);
        PX_EXT_PINNED_MEMORY_FREE(gpu,a.r);
        a.body->release();
        a.asset->release();
    }
    PX_RELEASE(floor);
    PX_RELEASE(ball);
    scene->release();
    return true;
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
    const bool plane=argc==3 && std::strcmp(argv[2],"--plane")==0;
    const bool sphere=argc==3 && std::strcmp(argv[2],"--sphere")==0;
    const bool mixed=argc==3 && std::strcmp(argv[2],"--mixed")==0;
    const auto kind=mixed?VolumePartner::Mixed:sphere?VolumePartner::Sphere:plane?VolumePartner::Plane:VolumePartner::Volume;
    bool ok=physics && context && context->contextIsValid() && cpu && (mixed || sphere || plane || argc==2) && !fopen_s(&out,argv[1],"wb");
    for(PxU32 i=0;ok && i<(sphere?36u:plane?32u:24u);++i) ok=run(*physics,*context,*cpu,i,out,kind);
    if(out && std::fclose(out)) ok=false;
    if(cpu) cpu->release();
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}
