// SPDX-License-Identifier: Apache-2.0
// Public API controls for batch insertion/removal and query-only attachment targets.
#include <PxPhysicsAPI.h>
#include <extensions/PxDeformableVolumeExt.h>
#include <initializer_list>
#include <cstdio>
#include <cstring>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include <PxVulkanDeformableVolume.h>
#include <PxVulkanDeformableSurface.h>
#include "RegressionDevice.h"
#endif
using namespace physx;
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable:4505)
#endif
#include "VolumePartners.h"
#include "SurfacePinCases.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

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

struct Trace
{
    float values[425]={};
    PxU32 count=0;
    bool add(const void* input,size_t bytes)
    {
        if(bytes%sizeof(float) || bytes>sizeof(values)-count*sizeof(float)) return false;
        std::memcpy(values+count,input,bytes);
        count+=PxU32(bytes/sizeof(float));
        return true;
    }
    bool valid(PxU32 n) const
    {
        if(count!=n) return false;
        for(PxU32 i=0;i<n;++i) if(!PxIsFinite(values[i])) return false;
        return true;
    }
};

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
    bool sample(Trace& trace)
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
        for(auto* values:{p,v,c,r}) if(!trace.add(values,64)) return false;
        const float extra[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                             body->getWakeCounter(),float(body->isSleeping())};
        return trace.add(extra,sizeof(extra));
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

enum class Case
{
    Single, Batch, AttachLater, Free, Reinsert, BatchReinsert, Delay, InitiallyDisabled, EditDisabled, EditDelayed,
    Migrate, BatchMigrate, ReleaseRigid, ReleaseDeformable, ReleaseScene
};

bool test(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace,Case scenario)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.gravity=PxVec3(0,-9.8125f,0);
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    struct Owner { PxScene* scene; ~Owner(){ PX_RELEASE(scene); } };
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    Owner world{sdk.createScene(desc)};
#else
    Owner world{PxCreateVulkanScene(sdk,desc,context)};
#endif
    if(!world.scene) return false;
    const bool foreign=scenario>=Case::Migrate,crossBatch=scenario>=Case::BatchMigrate;
#ifdef TEST_CUDA
    Owner away{nullptr};
#else
    Owner away{foreign?PxCreateVulkanScene(sdk,desc,context):nullptr};
#endif
    if(foreign && !away.scene) return false;
    const bool volume=(mode&2)!=0,kinematic=(mode&12)==4,dynamic=(mode&12)==8;
    const PxU32 setup=(mode&1)?11:0;
    Actor a;
    struct Targets
    {
        PxDeformableSurface* cloth=nullptr;
        PxRigidActor *rigid=nullptr;
        PxRigidStatic* companion=nullptr;
        PxDeformableAttachment* pin=nullptr;
        ~Targets() { PX_RELEASE(pin); PX_RELEASE(rigid); PX_RELEASE(companion); PX_RELEASE(cloth); }
    } target;
    PxVec4 state[9];
    if(volume)
    {
#ifdef TEST_CUDA
        a.cuda=&context;
        a.body=sdk.createDeformableVolume(context);
#else
        a.body=PxCreateVulkanDeformableVolume(sdk,context);
#endif
        if(!a.body || !attachPartner(sdk,*world.scene,*a.body,0,0,a.asset)) return false;
        PxDeformableVolumeExt::allocateAndInitializeHostMirror(*a.body,a.cuda,a.p,a.v,a.c,a.r);
        if(!a.p || !a.v || !a.c || !a.r) return false;
        initializeFloorBody(*a.body,0,a.p,a.v,a.c,a.r);
    }
    else
    {
#ifdef TEST_CUDA
        target.cloth=sdk.createDeformableSurface(context);
#else
        target.cloth=PxCreateVulkanDeformableSurface(sdk,context);
#endif
        if(!target.cloth || !setupPinnedSurface(sdk,*target.cloth,*world.scene,setup,state,1) ||
           !transfer(context,*target.cloth,state,true)) return false;
    }
    const PxTransform pose(PxVec3(.00390625f,0,0));
    auto* moving=kinematic || dynamic?sdk.createRigidDynamic(pose):nullptr;
    if(kinematic || dynamic)
    {
        if(!moving) return false;
        target.rigid=moving;
        moving->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,kinematic);
        moving->setCMassLocalPose(PxTransform(PxVec3(.015625f,-.03125f,.0625f)));
    }
    else target.rigid=sdk.createRigidStatic(pose);
    target.companion=sdk.createRigidStatic(PxTransform(PxVec3(10,10,10)));
    if(!target.rigid || !target.companion) return false;
    auto& scene=*world.scene;
    PxActor* actors[]={target.companion,target.rigid};
    auto insert=[&](bool batch){
        return batch?scene.addActors(actors,2):scene.addActor(*target.companion) && scene.addActor(*target.rigid);
    };
    auto endpoints=[&](){
        PxActor *first=nullptr,*second=nullptr;
        target.pin->getActors(first,second);
        return (setup&8?first:second)==target.rigid &&
               (setup&8?second:first)==(volume?static_cast<PxActor*>(a.body):static_cast<PxActor*>(target.cloth));
    };
    auto attach=[&](){
        target.pin=volume?anchorVolume(sdk,*a.body,target.rigid,a.p,setup):anchorSurface(sdk,*target.cloth,setup,target.rigid);
        return target.pin && endpoints();
    };
    const bool disabled=scenario==Case::InitiallyDisabled || scenario==Case::EditDisabled;
    const bool delayed=scenario==Case::Delay || scenario==Case::EditDelayed;
    if(disabled) target.rigid->setActorFlag(PxActorFlag::eDISABLE_SIMULATION,true);
    if(scenario==Case::AttachLater && !insert(true)) return false;
    if(scenario!=Case::Free && !attach()) return false;
    if(!delayed && scenario!=Case::AttachLater && !insert(scenario==Case::Batch || crossBatch)) return false;
    for(PxU32 f=0;f<5;++f)
    {
        if((scenario==Case::Reinsert || scenario==Case::BatchReinsert || foreign) && f==1)
        {
            if(scenario==Case::BatchReinsert || crossBatch) scene.removeActors(actors,2);
            else { scene.removeActor(*target.companion); scene.removeActor(*target.rigid); }
            if(target.rigid->getScene() || !endpoints()) return false;
            if(foreign)
            {
                if(crossBatch)
                {
                    if(!away.scene->addActors(actors,2)) return false;
                }
                else if(!away.scene->addActor(*target.companion) || !away.scene->addActor(*target.rigid)) return false;
                if(!endpoints() || target.rigid->getScene()!=away.scene) return false;
            }
        }
        if((scenario==Case::EditDisabled || scenario==Case::EditDelayed) && f==1)
            target.pin->updatePose(PxTransform(PxVec3(.00390625f,.0078125f,0)));
        if(f==2)
        {
            if(foreign)
            {
                if(scenario==Case::ReleaseScene) { PX_RELEASE(away.scene); }
                else if(crossBatch) away.scene->removeActors(actors,2);
                else { away.scene->removeActor(*target.companion); away.scene->removeActor(*target.rigid); }
                if(target.rigid->getScene() || !endpoints() || !insert(crossBatch) || !endpoints()) return false;
            }
            if((delayed || scenario==Case::Reinsert || scenario==Case::BatchReinsert) && !insert(scenario==Case::BatchReinsert)) return false;
            if(disabled) target.rigid->setActorFlag(PxActorFlag::eDISABLE_SIMULATION,false);
        }
        if(kinematic && moving->getScene()==&scene && !(moving->getActorFlags()&PxActorFlag::eDISABLE_SIMULATION))
            moving->setKinematicTarget(PxTransform(pose.p+PxVec3(float(f+1)/1024.f,0,0)));
        PxU32 status=0;
        if(foreign && f==1 && (!away.scene->simulate(1.f/128.f) ||
           !away.scene->fetchResults(true,&status) || status)) return false;
        if(!scene.simulate(1.f/128.f) || !scene.fetchResults(true,&status) || status) return false;
        if(volume)
        {
            if(!a.sample(trace)) return false;
        }
        else if(!transfer(context,*target.cloth,state,false) || !trace.add(state,sizeof(state))) return false;
        const auto t=target.rigid->getGlobalPose();
        const PxVec3 v=moving?moving->getLinearVelocity():PxVec3(0.f),w=moving?moving->getAngularVelocity():PxVec3(0.f);
        const float values[]={t.p.x,t.p.y,t.p.z,t.q.x,t.q.y,t.q.z,t.q.w,v.x,v.y,v.z,w.x,w.y,w.z};
        if(!trace.add(values,sizeof(values))) return false;
        if(foreign && !endpoints()) return false;
    }
    if(scenario==Case::ReleaseRigid || scenario==Case::ReleaseDeformable)
    {
        scene.removeActors(actors,2);
        if(!away.scene->addActors(actors,2) || !endpoints()) return false;
        for(PxU32 i=0;i<2;++i)
        {
            if((i==0)==(scenario==Case::ReleaseRigid)) { PX_RELEASE(target.rigid); }
            else if(volume) { PX_RELEASE(a.body); }
            else PX_RELEASE(target.cloth);
            if(!endpoints()) return false;
            PxU32 status=0;
            if(!scene.simulate(1.f/128.f) || !scene.fetchResults(true,&status) || status ||
               !away.scene->simulate(1.f/128.f) || !away.scene->fetchResults(true,&status) || status) return false;
        }
    }
    return true;
}

#ifndef TEST_CUDA
struct Comparison
{
    const char* name;
    PxU32 total=0,over=0;
    float peak=0;
    void add(PxU32 mode,const Trace& a,const Trace& b)
    {
        for(PxU32 i=0;i<a.count;++i)
        {
            const float d=PxAbs(a.values[i]-b.values[i]);
            if(d>1.e-5f && !over++)
                std::printf("%s first difference mode=%u frame=%u field=%u %.9g vs %.9g\n",
                            name,mode,i/(a.count/5),i%(a.count/5),a.values[i],b.values[i]);
            peak=PxMax(peak,d);
        }
        total+=a.count;
    }
    void report() const
    {
        std::printf("%s %u/%u above 1e-5 max %.9g\n",name,over,total,peak);
    }
};
#endif

int check(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,FILE* file)
{
#ifndef TEST_CUDA
    Comparison raw{"Batch stock"},single{"Single insertion"},later{"Attach after batch"},free{"No attachment"};
    Comparison reinsert{"Batch reinsertion"},enable{"Enable simulation"},edit{"Edit while disabled"};
    Comparison moved{"Scene migration"},stockFree{"Stock batch vs no attachment"};
#endif
    // One surface and one volume per rigid actor type. Even modes use PGS
    // and a vertex. Odd modes use TGS and a triangle or tetrahedron.
    for(PxU32 mode:{1u,2u,4u,7u,9u,10u})
    {
        const PxU32 n=(mode&2)?425:245;
        const bool moving=mode>=4;
        auto simulate=[&](Case scenario,Trace& trace){
            return test(sdk,gpu,cpu,mode,trace,scenario) && trace.valid(n);
        };
        Trace refs[6];
        const Case cases[]={Case::Single,Case::Batch,Case::AttachLater,Case::Free,Case::Reinsert,Case::Delay};
        for(PxU32 i=0;i<(moving?6u:5u);++i)
        {
            auto& r=refs[i];
#ifdef TEST_CUDA
            if(!simulate(cases[i],r) || std::fwrite(r.values,sizeof(float),n,file)!=n) return 1;
#else
            PX_UNUSED(cases);
            r.count=n;
            if(std::fread(r.values,sizeof(float),n,file)!=n || !r.valid(n)) return 1;
#endif
        }
#ifndef TEST_CUDA
        Trace batch,unbound,again;
        if(!simulate(Case::Batch,batch) || !simulate(Case::Free,unbound) ||
           !simulate(Case::BatchReinsert,again)) return 1;
        raw.add(mode,batch,refs[1]);
        single.add(mode,batch,refs[0]);
        later.add(mode,batch,refs[2]);
        free.add(mode,unbound,refs[3]);
        stockFree.add(mode,refs[1],refs[3]);
        reinsert.add(mode,again,refs[4]);
        if(moving)
        {
            // A query-only body has no simulation node. Delay insertion
            // in the CUDA control until the activation frame instead.
            Trace disabled,edited,delayed;
            if(!simulate(Case::InitiallyDisabled,disabled) || !simulate(Case::EditDisabled,edited) ||
               !simulate(Case::EditDelayed,delayed)) return 1;
            enable.add(mode,disabled,refs[5]);
            edit.add(mode,edited,delayed);
        }
        Trace control;
        if(!simulate(Case::Migrate,control)) return 1;
        for(Case scenario:{Case::BatchMigrate,Case::ReleaseRigid,Case::ReleaseDeformable,Case::ReleaseScene})
        {
            Trace actual;
            if(!simulate(scenario,actual)) return 1;
            moved.add(mode,actual,control);
        }
#endif
    }
#ifdef TEST_CUDA
    return std::ftell(file)==45560?0:1;
#else
    if(std::fgetc(file)!=EOF || std::ferror(file)) return 1;
    raw.report();
    stockFree.report();
    PxU32 over=0,total=0;
    for(auto* item:{&single,&later,&free,&reinsert,&enable,&edit,&moved})
    {
        item->report();
        over+=item->over;
        total+=item->total;
    }
    std::printf("FEM batch controls %u/%u above 1e-5\n",over,total);
    if(over || total!=18760 || raw.total!=2010) return 1;
    return raw.over?2:0;
#endif
}
}

int main(int argc,char** argv)
{
#ifdef TEST_CUDA
    if(argc!=2) return 1;
#else
    if(!regressionDevice::parse(argc,argv,2)) return 1;
#endif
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
#ifdef TEST_CUDA
    const char* access="wbx";
#else
    const char* access="rb";
#endif
    int result=ok && sdk && cpu && !fopen_s(&file,argv[1],access)?check(*sdk,*ctx,*cpu,file):1;
    if(file && std::fclose(file)) result=1;
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    base->release();
    return result;
}
