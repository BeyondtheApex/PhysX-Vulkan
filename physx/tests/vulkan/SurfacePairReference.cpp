// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>

#include <cstdio>
#include <cstring>
using namespace physx;
#include "SurfacePairCases.h"
namespace {
struct Hook : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
bool run(PxPhysics& sdk,PxCudaContextManager& gpu,PxCpuDispatcher& cpu,PxU32 mode,FILE* out,PxU32 kind)
{
    const bool grid=kind==3,linked=kind==2 || grid,adjacent=kind!=0,masked=kind==4,trio=kind==5;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.cudaContextManager=&gpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    setupDuoScene(desc,mode);
    auto* scene=sdk.createScene(desc);
    PxDeformableSurface* actors[]={sdk.createDeformableSurface(gpu),sdk.createDeformableSurface(gpu),trio?sdk.createDeformableSurface(gpu):nullptr};
    PxVec4 fieldsHost[3][75];
    bool ok=scene!=nullptr;
    const PxU32 n=grid?25:3;
    auto transfer=[&](PxDeformableSurface* actor,PxVec4* state,bool upload){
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
    for(PxU32 step=0;ok && step<2;++step)
    {
        const PxU32 id=linked?step:step^((mode>>6)&1u);
        ok=actors[id] && (grid?setupPatch:setupDuo)(sdk,*actors[id],*scene,mode,fieldsHost[id],id,adjacent) &&
           transfer(actors[id],fieldsHost[id],true);
    }
    if(ok && trio) ok=actors[2] && setupDuo(sdk,*actors[2],*scene,mode|32,fieldsHost[2],1,true) &&
                        transfer(actors[2],fieldsHost[2],true);
    auto* link=ok && linked?stitch(sdk,*actors[0],*actors[1],mode,grid):nullptr;
    auto* mask=ok && masked?maskDuo(sdk,actors,mode):nullptr;
    ok=ok && (!linked || link) && (!masked || mask);
    for(PxU32 f=0;ok && f<duoFrames;++f)
    {
        if(f==8 && (mode&128)) PX_RELEASE(link);
        ok=scene->simulate(1.f/64.f) && scene->fetchResults(true);
        for(PxU32 id=0;ok && id<(trio?3u:2u);++id)
        {
            auto* actor=actors[id];
            auto* state=fieldsHost[id];
            if(!transfer(actor,state,false)) { ok=false; break; }
            for(PxU32 i=0;i<3*n;++i) if(!state[i].isFinite()) ok=false;
            const auto b=actor->getWorldBounds(1.f);
            const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                                 actor->getWakeCounter(),actor->isSleeping()?1.f:0.f};
            ok=ok && !b.isEmpty() && b.isValid() && std::fwrite(state,48*n,1,out)==1 && std::fwrite(stats,sizeof(stats),1,out)==1;
        }
    }
    PX_RELEASE(mask);
    PX_RELEASE(link);
    for(auto*& item:actors) PX_RELEASE(item);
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
    const PxU32 kind=argc==3?PxU32(argv[2][0]-'0'):6;
    bool ok=kind<6 && physics && context && context->contextIsValid() && cpu && argc==3 && !fopen_s(&out,argv[1],"wb");
    for(PxU32 i=0;ok && i<(kind==2 || kind==3?256u:duoModes);++i)
        if(kind!=5 || !(i&32)) ok=run(*physics,*context,*cpu,i,out,kind);
    if(out && std::fclose(out)) ok=false;
    if(cpu) cpu->release();
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}
