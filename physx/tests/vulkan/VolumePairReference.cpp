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
    bool write(PxCudaContextManager& gpu,FILE* out,PxU32 n)
    {
        gpu.acquireContext();
        auto* context=gpu.getCudaContext();
        auto read=[&](PxVec4* dst,PxVec4* src){
            if(context->memcpyDtoH(dst,reinterpret_cast<CUdeviceptr>(src),16*n)!=0) return false;
            for(PxU32 i=0;i<n;++i) if(!dst[i].isFinite()) return false;
            return std::fwrite(dst,16*n,1,out)==1;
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
    const bool tetPair=kind==VolumePartner::TetPair;
    const bool dense=kind==VolumePartner::Interior;
    const bool filtered=kind==VolumePartner::Filtered;
    const bool rigid=volumeCases[PxU32(kind)].single;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.gravity=rigid?PxVec3(-9.8125f,0,0):PxVec3(0,-9.8125f,0);
    desc.cpuDispatcher=&dispatch;
    desc.cudaContextManager=&gpu;
    const bool anchorPair=kind==VolumePartner::AnchorPair;
    if(anchorPair) mode+=32;
    desc.filterShader=(anchorPair || (tetPair && (mode&32)))?suppressVolumeTwins:PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    auto* scene=sdk.createScene(desc);
    if(!scene) return false;
    PxRigidStatic *floor=nullptr,*ball=nullptr;
    const bool compound=kind==VolumePartner::Compound;
    const bool moving=kind==VolumePartner::Moving;
    const bool dynamic=moving || kind==VolumePartner::Dynamic || compound;
    const bool mask=kind==VolumePartner::DriverMask;
    if(mask) mode+=48;
    const bool driverFilter=kind==VolumePartner::DriverFilter || mask;
    const bool prescribed=kind==VolumePartner::Kinematic || driverFilter;
    PxRigidDynamic* driver=moving?anchorDriver(sdk,*scene,mode):dynamic?volumeDynamic(sdk,*scene,mode,compound):prescribed?volumeDriver(sdk,*scene,driverFilter?(mode/8)*16:mode):nullptr;
    PxRigidDynamic* peer=nullptr;
    if(driverFilter && !volumeCompanion(sdk,*scene,mode,floor,peer)) return false;
    const bool fixedAnchor=anchorPair || kind==VolumePartner::Anchor || kind==VolumePartner::AnchorIdentity || kind==VolumePartner::AnchorRetain;
    if(fixedAnchor)
    {
        if(!anchorObstacles(sdk,*scene,kind,mode,floor,ball)) return false;
    }
    else if((prescribed || dynamic)?!driver:!volumeObstacles(sdk,*scene,kind,mode,floor,ball)) return false;
    const PxU32 count=rigid && !anchorPair?1:2;
    Partner actors[2]={};
    for(PxU32 i=0;i<count;++i)
    {
        auto& a=actors[i];
        a.body=sdk.createDeformableVolume(gpu);
        if(!a.body || !attachPartner(sdk,*scene,*a.body,anchorPair?0:i,(dense || prescribed || dynamic || fixedAnchor)?mode%2:mode,a.asset,dense)) return false;
        if(tetPair && mode>=64) a.body->setSolverIterationCounts(i?5:(mode&8)?10:6,2);
        if(anchorPair || tetPair) a.body->getShape()->setSimulationFilterData(PxFilterData(0,0,1,0));
        if(prescribed && mode>=128) a.body->setSolverIterationCounts(5,2);
        PxDeformableVolumeExt::allocateAndInitializeHostMirror(*a.body,&gpu,a.p,a.v,a.c,a.r);
        if(!a.p || !a.v || !a.c || !a.r) return false;
        if(dense) initializePartner(*a.body,0,0,a.p,a.v,a.c,a.r);
        else if(rigid) initializeFloorBody(*a.body,(filtered || prescribed || dynamic || fixedAnchor)?mode&1:mode,a.p,a.v,a.c,a.r);
        else initializePartner(*a.body,i,tetPair?mode%16:mode,a.p,a.v,a.c,a.r);
    }
    PxDeformableAttachment *anchor=nullptr,*extra=nullptr;
    if(tetPair && !(anchor=attachVolumes(sdk,*actors[0].body,*actors[1].body,mode))) return false;
    if(anchorPair && !(extra=anchorVolume(sdk,*actors[1].body,floor,actors[1].p,mode^8))) return false;
    if(moving && !(anchor=anchorVolume(sdk,*actors[0].body,driver,actors[0].p,mode))) return false;
    if(fixedAnchor && !(anchor=anchorVolume(sdk,*actors[0].body,floor,actors[0].p,mode))) return false;
    PxDeformableElementFilter* filter=nullptr;
    // The stock heightfield kernel has no element filter input. This
    // separate capture disables only that shape for the same four steps.
    PxShape* field=nullptr;
    if(mask)
    {
        if(driver->getShapes(&field,1)!=1) return false;
        field->setFlag(PxShapeFlag::eSIMULATION_SHAPE,false);
    }
    else if(driverFilter)
    {
        PxRigidActor* target=(mode&4)?(peer?static_cast<PxRigidActor*>(peer):floor):driver;
        filter=filterRigid(sdk,*actors[0].body,*target,mode);
        if(!filter) return false;
    }
    if(compound && mode>=80 && !(filter=filterRigid(sdk,*actors[0].body,*driver,mode))) return false;
    if(filtered && !(filter=filterRigid(sdk,*actors[0].body,*floor,mode))) return false;
    if(!tetPair && !rigid && mode>=16 && !(filter=filterPartners(sdk,*actors[0].body,*actors[1].body,mode))) return false;
    for(PxU32 f=0;f<(dense?4u:32u);++f)
    {
        if(kind==VolumePartner::HullPair || kind==VolumePartner::SdfPair)
        {
            if(f==8) scene->removeActor(*ball);
            if(f==12 && !scene->addActor(*ball)) return false;
        }
        if(field && f==4) field->setFlag(PxShapeFlag::eSIMULATION_SHAPE,true);
        if(tetPair && f==20) PX_RELEASE(anchor);
        if(f==4) PX_RELEASE(filter);
        if(anchorPair)
        {
            if(f==3 && floor)
            {
                scene->removeActor(*floor);
                if(!scene->addActor(*floor)) return false;
            }
            moveAnchor(extra,mode|16,f);
            moveAnchor(anchor,mode|16,f);
        }
        else if(fixedAnchor && !(kind==VolumePartner::AnchorRetain && worldTet(mode) && f==24))
            moveAnchor(anchor,mode,f);
        if(moving)
        {
            if(!moveEndpoint(*scene,*driver,mode,f)) return false;
            moveAnchor(anchor,mode|16,f);
        }
        if(driverFilter) moveDrivers(driver,floor,peer,mode,f);
        else if(prescribed && driver) driveVolume(*driver,mode,f);
        PxU32 status=0;
        if(!scene->simulate(1.f/128.f) || !scene->fetchResults(true,&status) || status) return false;
        for(PxU32 i=0;i<count;++i) if(!actors[i].write(gpu,out,dense?729:4)) return false;
        if(dynamic)
        {
            float state[16];
            dynamicState(*driver,state);
            for(float value:state) if(!PxIsFinite(value)) return false;
            if(std::fwrite(state,sizeof(state),1,out)!=1) return false;
        }
        if(rigid || tetPair) continue;
        if(!f || (mode>=16 && f==4)) std::printf("mode %u target %.8g tip %.8g\n",mode,actors[0].v[0].z,actors[1].v[0].z);
    }
    PX_RELEASE(extra);
    PX_RELEASE(anchor);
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
    PX_RELEASE(peer);
    PX_RELEASE(driver);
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
    PxU32 index=0;
    if(argc==3)
    {
        for(;index<PX_ARRAY_SIZE(volumeCases);++index)
            if(std::strncmp(argv[2],"--",2)==0 && std::strcmp(argv[2]+2,volumeCases[index].flag)==0) break;
    }
    bool ok=physics && context && context->contextIsValid() && cpu && (argc==2 || argc==3) &&
            index<PX_ARRAY_SIZE(volumeCases) && !fopen_s(&out,argv[1],"wb");
    for(PxU32 i=0;ok && i<volumeCases[index].modes;++i) ok=run(*physics,*context,*cpu,i,out,VolumePartner(index));
    if(out && std::fclose(out)) ok=false;
    if(cpu) cpu->release();
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}
