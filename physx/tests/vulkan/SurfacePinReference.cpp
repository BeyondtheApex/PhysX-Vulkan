// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>

#include <charconv>
#include <cstdio>
#include <cstring>
using namespace physx;
#include "SurfacePinCases.h"
namespace {
struct Hook : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
bool run(PxPhysics& sdk,PxCudaContextManager& gpu,PxCpuDispatcher& cpu,PxU32 mode,PxU32 index,FILE* out)
{
    const PxU32 kind=surfaceScenario(index);
    const bool filtering=(index>=11 && index<=14) || (index>=18 && index<=19) || index==26 || index==27 || (index>=36 && index<=39) || index==44 || index==45;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.cudaContextManager=&gpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    setupPinnedSurfaceScene(desc,mode,kind);
    auto* scene=sdk.createScene(desc);
    auto* actor=sdk.createDeformableSurface(gpu);
    PxVec4 state[75];
    bool ok=scene && actor && setupPinnedSurface(sdk,*actor,*scene,mode,state,kind);
    const PxU32 n=usesSurfaceGrid(kind)?25u:3u;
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
    const bool obstacle=kind>=3;
    PxRigidStatic* rigid=nullptr;
    if(obstacle && ok)
    {
        rigid=index==48?addSurfaceTerrain(sdk,*scene,mode,kind,false,true):addSurfaceObstacle(sdk,*scene,mode,kind);
        ok=rigid!=nullptr;
    }
    else if(kind)
    {
        rigid=sdk.createRigidStatic(kind==2?pinStaticPose(false):PxTransform(PxIdentity));
        ok=ok && rigid && scene->addActor(*rigid);
    }
    auto* mask=ok && filtering?filterSurface(sdk,*actor,*rigid,mode,usesSurfaceGrid(kind),false):nullptr;
    auto* extra=ok && filtering && (mode&64)?filterSurface(sdk,*actor,*rigid,mode,usesSurfaceGrid(kind),true):nullptr;
    if(filtering) ok=ok && mask && (!(mode&64) || extra);
    const bool attached=!obstacle || (!filtering && (mode&64));
    auto* link=ok && attached?anchorSurface(sdk,*actor,mode,obstacle?nullptr:rigid):nullptr;
    ok=ok && (!attached || link);
    for(PxU32 f=0;ok && f<pinFrames;++f)
    {
        if(filtering && (mode&8) && f==4) PX_RELEASE(mask);
        if(filtering && f==11) PX_RELEASE(extra);
        if(kind==2 && f==2) rigid->setGlobalPose(pinStaticPose(true));
        if(!obstacle && f==4 && (mode&32)) link->updatePose(PxTransform(PxVec3(0,.00390625f,0)));
        if(!obstacle && f==8 && (mode&64)) PX_RELEASE(link);
        if(usesSurfaceGrid(kind) && (mode&32))
        {
            if(f==5) scene->removeActor(*rigid);
            if(f==9 && !scene->addActor(*rigid)) { ok=false; break; }
        }
        scene->simulate(1.f/64.f);
        ok=scene->fetchResults(true) && transfer(false);
        if(!ok) break;
        for(PxU32 i=0;i<3*n;++i) if(!state[i].isFinite()) ok=false;
        const auto b=actor->getWorldBounds(1.f);
        const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                             actor->getWakeCounter(),actor->isSleeping()?1.f:0.f};
        ok=ok && !b.isEmpty() && b.isValid() && std::fwrite(state,48*n,1,out)==1 && std::fwrite(stats,sizeof(stats),1,out)==1;
    }
    PX_RELEASE(extra);
    PX_RELEASE(mask);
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
    PxU32 kind=PX_MAX_U32;
    PxU32 first=0,end=pinModes;
    if(argc==4)
    {
        // A diagnostic capture may request one mode. The stock trace
        // command still writes the full set in its original order.
        const char* last=argv[3]+std::strlen(argv[3]);
        const auto result=std::from_chars(argv[3],last,first);
        if(result.ec==std::errc() && result.ptr==last && first<pinModes) end=first+1;
        else end=0;
    }
    if(argc==3 || (argc==4 && end!=0))
    {
        if((argv[2][0]>='1' && argv[2][0]<='4') && argv[2][1]>='0' && argv[2][1]<='9' && !argv[2][2]) kind=10u*PxU32(argv[2][0]-'0')+PxU32(argv[2][1]-'0');
        else if(argv[2][0]>='0' && argv[2][0]<='9' && !argv[2][1]) kind=PxU32(argv[2][0]-'0');
    }
    bool ok=physics && context && context->contextIsValid() && cpu && (kind<=27 || (kind>=31 && kind<=39) || (kind>=42 && kind<=45) || kind==48) && kind!=20 && kind!=21 && kind!=5 && kind!=8 &&
            !fopen_s(&out,argv[1],"wb");
    for(PxU32 i=first;ok && i<end;++i) ok=run(*physics,*context,*cpu,i,kind,out);
    if(out && std::fclose(out)) ok=false;
    if(cpu) cpu->release();
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}
