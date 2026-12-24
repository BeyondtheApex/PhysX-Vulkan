// SPDX-License-Identifier: Apache-2.0
// Public FEM active lists, wake transitions and cloth broad-phase callbacks.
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
#include "SurfaceSelfCases.h"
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

struct Recorder
{
    FILE* file;
    PxU32 index=0,mode=0,scenario=0,updates=0,frame=0,field=0,over=0;
    float peak=0;
    bool add(const void* ptr,size_t bytes)
    {
        if(bytes%sizeof(float) || bytes>64) return false;
        const PxU32 n=PxU32(bytes/sizeof(float));
        float actual[16];
        std::memcpy(actual,ptr,bytes);
        for(PxU32 i=0;i<n;++i) if(!PxIsFinite(actual[i])) return false;
#ifdef TEST_CUDA
        if(std::fwrite(actual,sizeof(float),n,file)!=n) return false;
#else
        float stock[16];
        if(std::fread(stock,sizeof(float),n,file)!=n) return false;
        for(PxU32 i=0;i<n;++i)
        {
            if(!PxIsFinite(stock[i])) return false;
            const float d=PxAbs(actual[i]-stock[i]);
            peak=PxMax(peak,d);
            if(d>1.e-5f)
            {
                if(!over) std::printf("First difference mode=%u case=%u updates=%u frame=%u field=%u %.9g vs %.9g\n",
                                      mode,scenario,updates,frame,field+i,actual[i],stock[i]);
                ++over;
            }
        }
#endif
        field+=n;
        index+=n;
        return true;
    }
};

struct Events : PxSimulationFilterCallback
{
    PxU32 found=0,lost=0;
    PxFilterFlags pairFound(PxU64,PxFilterObjectAttributes,PxFilterData,const PxActor*,const PxShape*,
                            PxFilterObjectAttributes,PxFilterData,const PxActor*,const PxShape*,PxPairFlags& flags) override
    {
        flags=PxPairFlag::eCONTACT_DEFAULT;
        ++found;
        return PxFilterFlag::eNOTIFY;
    }
    void pairLost(PxU64,PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,bool removed) override
    {
        if(!removed) ++lost;
    }
    bool statusChange(PxU64&,PxPairFlags&,PxFilterFlags&) override { return false; }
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
    bool sample(Recorder& out)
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
        for(auto* values:{p,v,c,r}) if(!out.add(values,64)) return false;
        const float extra[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                             body->getWakeCounter(),float(body->isSleeping())};
        return out.add(extra,sizeof(extra));
    }
};

bool transfer(Context& context,PxDeformableSurface& actor,PxVec4* state,bool upload,PxU32 n)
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
        auto* host=state+n*i;
        ok&=(upload?cuda->memcpyHtoD(device,host,16*n):cuda->memcpyDtoH(host,device,16*n))==0;
    }
    context.releaseContext();
    if(upload && ok) actor.markDirty(all);
    return ok;
#else
    PX_UNUSED(context);
    PxVulkanSurfaceHostData data={state,state+n,state+2*n,n};
    return upload?PxUploadVulkanSurfaceData(actor,data,all):PxDownloadVulkanSurfaceData(actor,data,all);
#endif
}

enum class Case { Alone, Static, Dynamic, Impact, DisableSleep, WithSurface, WithVolume, Scan, Initial,
                  MovePin, ReleasePin, RemoveRigid, ReleaseTetra, SelfPair };

bool test(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,Recorder& out,PxU32 mode,Case kind,PxU32 updates=0,
          bool detached=false)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.gravity=PxVec3(0.f);
    desc.cpuDispatcher=&cpu;
    out.mode=mode;
    out.scenario=PxU32(kind);
    out.updates=updates;
    const bool late=kind==Case::Impact && (mode&4);
    const bool sweep=kind==Case::Scan || kind==Case::Initial;
    const bool moving=kind==Case::Dynamic || kind==Case::Impact || kind==Case::DisableSleep;
    const bool self=kind==Case::SelfPair;
    const PxU32 n=self?6u:3u;
    if(self) setupSelfScene(desc,mode&7);
    const bool pin=kind>=Case::MovePin && !self;
    const bool tetra=kind==Case::ReleaseTetra;
    const bool paired=kind==Case::WithSurface || kind==Case::WithVolume || tetra || self;
    Events events;
    desc.filterShader=PxDefaultSimulationFilterShader;
    if((moving && !(mode&8)) || kind==Case::Static || sweep)
    {
        desc.filterShader=[](PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                             PxPairFlags& flags,const void*,PxU32)->PxFilterFlags {
            flags=PxPairFlag::eCONTACT_DEFAULT;
            return PxFilterFlag::eNOTIFY;
        };
        desc.filterCallback=&events;
    }
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    if(kind==Case::DisableSleep) desc.flags|=PxSceneFlag::eDISABLE_SLEEPING;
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
    const bool volume=!self && (mode&2)!=0;
    auto& scene=*world.scene;
    const float drift=sweep || pin?0.f:.015625f;
    const PxU32 setup=(mode&1)?11:0;
    struct Fixture
    {
        Actor a;
        PxVec4 state[18];
        PxDeformableSurface* cloth=nullptr;
        ~Fixture(){ PX_RELEASE(cloth); }
        PxDeformableBody& body() const { return a.body?static_cast<PxDeformableBody&>(*a.body):*cloth; }
    } primary,sibling;
    struct Target
    {
        PxRigidActor* rigid=nullptr;
        PxDeformableAttachment* attachment=nullptr;
        ~Target() { PX_RELEASE(attachment); PX_RELEASE(rigid); }
    } target;
    auto initialize=[&](Fixture& sample,bool isVolume,float speed,float offset){
        auto& state=sample.state;
        auto& a=sample.a;
        if(isVolume)
        {
#ifdef TEST_CUDA
            a.cuda=&context;
            a.body=sdk.createDeformableVolume(context);
#else
            a.body=PxCreateVulkanDeformableVolume(sdk,context);
#endif
            if(!a.body || !attachPartner(sdk,scene,*a.body,0,0,a.asset)) return false;
            PxDeformableVolumeExt::allocateAndInitializeHostMirror(*a.body,a.cuda,a.p,a.v,a.c,a.r);
            if(!a.p || !a.v || !a.c || !a.r) return false;
            PxDeformableVolumeExt::transform(*a.body,PxTransform(PxVec3(offset,2,0)),1.f,a.p,a.v,a.c,a.r);
            PxDeformableVolumeExt::updateMass(*a.body,100.f,50.f,a.p);
            for(PxU32 i=0;i<4;++i) a.v[i]=PxVec4(speed,0,0,a.v[i].w);
            PxDeformableVolumeExt::copyToDevice(*a.body,PxDeformableVolumeDataFlag::eALL,a.p,a.v,a.c,a.r);
        }
        else
        {
#ifdef TEST_CUDA
            sample.cloth=sdk.createDeformableSurface(context);
#else
            sample.cloth=PxCreateVulkanDeformableSurface(sdk,context);
#endif
            if(!sample.cloth) return false;
            if(self)
            {
                if(!setupSelf(sdk,*sample.cloth,scene,mode&7,state,0)) return false;
                for(PxU32 i=0;i<n;++i)
                {
                    state[i].x+=offset;
                    state[2*n+i].x+=offset;
                }
            }
            else
            {
                if(!setupPinnedSurface(sdk,*sample.cloth,scene,setup,state,1,offset)) return false;
                for(PxU32 i=0;i<n;++i) state[i+n].x=speed;
            }
            if(!transfer(context,*sample.cloth,state,true,n)) return false;
        }
        return true;
    };
    if(!initialize(primary,volume,drift,0)) return false;
    auto addSibling=[&](){ return initialize(sibling,tetra || kind==Case::WithVolume,tetra?0.f:.625f,tetra?0.f:8.f); };
    const PxU32 change=self?(mode>>3):(paired && !tetra?mode>>2:0);
    bool present=paired && change!=1;
    if(present && !addSibling()) return false;
    auto sampleState=[&](Fixture& sample){
        if(sample.a.body) return sample.a.sample(out);
        auto& state=sample.state;
        auto& item=*sample.cloth;
        if(!transfer(context,item,state,false,n)) return false;
        for(PxU32 i=0;i<3*n;i+=3) if(!out.add(state+i,48)) return false;
        const auto b=item.getWorldBounds(1.f);
        const float extra[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                              item.getWakeCounter(),float(item.isSleeping())};
        return out.add(extra,sizeof(extra));
    };
    const PxTransform pose(PxVec3(64,64,64));
    auto& body=primary.body();
    if(!self)
    {
        body.setSleepThreshold(.25f);
        body.setSettlingThreshold(.25f);
        body.setSettlingDamping(0.f);
    }
    if(pin)
    {
        // Keep an initially satisfied point fixed until both nodes can sleep.
        using Type=PxDeformableAttachmentTargetType;
        PxDeformableAttachmentData data;
        PxU32 id=0;
        PxVec4 weights(.25f);
        PxVec4 point=volume?primary.a.p[0]:primary.state[0];
        point.w=0;
        data.actor[0]=&body;
        data.indices[0]={&id,4,1};
        if(tetra)
        {
            sibling.body().setWakeCounter(1.f/64.f);
            data.actor[1]=&sibling.body();
            data.type[0]=data.type[1]=Type::eTETRAHEDRON;
            data.indices[1]={&id,4,1};
            data.coords[0]=data.coords[1]={&weights,16,1};
        }
        else
        {
            if(!(mode&4))
            {
                target.rigid=sdk.createRigidStatic(PxTransform(PxIdentity));
                if(!target.rigid || ((!detached || (mode&8)) && !scene.addActor(*target.rigid))) return false;
            }
            data.actor[1]=target.rigid;
            data.type[0]=Type::eVERTEX;
            data.type[1]=target.rigid?Type::eRIGID:Type::eWORLD;
            data.coords[1]={&point,16,1};
        }
        target.attachment=sdk.createDeformableAttachment(data);
        if(!target.attachment) return false;
    }
    if(!self) body.setWakeCounter(sweep?.4f:1.f/64.f);
    if(sweep) primary.cloth->setNbCollisionPairUpdatesPerTimestep(updates);
    if(moving || kind==Case::Static || sweep)
    {
        target.rigid=moving?static_cast<PxRigidActor*>(sdk.createRigidDynamic(pose)):sdk.createRigidStatic(pose);
        auto* mat=sdk.createMaterial(.3f,.2f,0.f);
        if(!mat) return false;
        auto* shape=sdk.createShape(PxSphereGeometry(.25f),*mat,true);
        mat->release();
        const bool ok=target.rigid && shape && target.rigid->attachShape(*shape) && (late || scene.addActor(*target.rigid));
        PX_RELEASE(shape);
        if(!ok) return false;
        if(moving) static_cast<PxRigidDynamic*>(target.rigid)->setLinearVelocity(PxVec3(1,0,0));
    }
    for(PxU32 f=0;f<16;++f)
    {
        out.frame=f;
        out.field=0;
        if(change && f==1)
        {
            if(present) scene.removeActor(sibling.body());
            else if(!addSibling()) return false;
            present=!present;
        }
        if(change==3 && f==2)
        {
            // Restore the peer from its last published frame.
            if(!scene.addActor(sibling.body())) return false;
            if(sibling.cloth)
            {
                if(!transfer(context,*sibling.cloth,sibling.state,true,n)) return false;
            }
            else
            {
                auto& a=sibling.a;
                PxDeformableVolumeExt::copyToDevice(*a.body,PxDeformableVolumeDataFlag::eALL,a.p,a.v,a.c,a.r);
            }
            present=true;
        }
        if(sweep)
        {
            const float gap=.09375f+.03125f*(kind==Case::Initial?float(f):PxAbs(float(f)-8.f));
            target.rigid->setGlobalPose(PxTransform(PxVec3(.25f,.25f,-.25f-gap)));
        }
        else if(f==7 && kind==Case::Impact)
        {
            const PxVec3 at=volume?PxVec3(0,2,-.234375f):PxVec3(.25f,.25f,-.234375f);
            target.rigid->setGlobalPose(PxTransform(at));
            if(late && !scene.addActor(*target.rigid)) return false;
        }
        if(!self && !sweep && f==8) scene.setGravity(PxVec3(0,-9.8125f,0));
        if(!self && !pin && !sweep && f==(kind==Case::Impact?15u:12u)) body.setWakeCounter(.4f);
        if(pin)
        {
            if(detached)
            {
                // A dormant, unbound connector has no scene handle to remove.
                if(f==1 && (mode&8))
                {
                    scene.removeActor(*target.rigid);
                    body.setWakeCounter(1.f/64.f);
                }
                if(f==9 && !scene.addActor(*target.rigid)) return false;
                if(f==12) body.setWakeCounter(.4f);
            }
            if(f==7)
            {
                if(kind==Case::MovePin) target.attachment->updatePose(PxTransform(PxVec3(.0078125f,0,0)));
                else if(kind==Case::RemoveRigid) scene.removeActor(*target.rigid);
                else { PX_RELEASE(target.attachment); }
            }
            const float before[]={body.getWakeCounter(),float(body.isSleeping()),
                                  tetra?sibling.body().getWakeCounter():0.f,float(tetra && sibling.body().isSleeping())};
            if(!out.add(before,sizeof(before))) return false;
        }
        PxU32 status=0;
        if(!scene.simulate(self?1.f/64.f:1.f/128.f) || !scene.fetchResults(true,&status) || status) return false;
        if(!sampleState(primary) || (present && !sampleState(sibling))) return false;
        if(target.rigid && !pin)
        {
            const auto x=target.rigid->getGlobalPose();
            const auto* driver=moving?static_cast<PxRigidDynamic*>(target.rigid):nullptr;
            const auto v=moving?driver->getLinearVelocity():PxVec3(0.f);
            const auto w=moving?driver->getAngularVelocity():PxVec3(0.f);
            const float data[]={x.p.x,x.p.y,x.p.z,x.q.x,x.q.y,x.q.z,x.q.w,v.x,v.y,v.z,w.x,w.y,w.z,
                                float(moving && (!late || f>=7) && driver->isSleeping()),float(events.found),float(events.lost)};
            if(!out.add(data,sizeof(data))) return false;
        }
    }
    return true;
}

#ifdef TEST_FEM_FILTER_LIFETIME
// The simulation callback and shader-only paths must preserve killed pairs
// until broad-phase separation or resetFiltering, including across sleep.
enum class Edit { Kill, Suppress, Reset, Separate, Reinsert, Reuse, Initial, Late };

PxFilterFlags editFilter(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                         PxPairFlags& pairs,const void*,PxU32)
{
    pairs=PxPairFlag::eCONTACT_DEFAULT;
    const PxU32 policy=a.word0|b.word0;
    if(policy==1) return PxFilterFlag::eKILL;
    if(policy==2) return PxFilterFlag::eSUPPRESS;
    if((a.word1|b.word1)!=0) return PxFilterFlag::eNOTIFY;
    return PxFilterFlag::eDEFAULT;
}

bool filterLifetime(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,Recorder& out,PxU32 mode,Edit edit)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.gravity=PxVec3(0.f);
    desc.cpuDispatcher=&cpu;
    Events events;
    desc.filterShader=editFilter;
    if(mode&2) desc.filterCallback=&events;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    struct Owner
    {
        PxScene* scene=nullptr;
        PxDeformableSurface* cloth=nullptr;
        PxRigidActor* rigid=nullptr;
        PxShape* shape=nullptr;
        ~Owner(){ PX_RELEASE(shape); PX_RELEASE(cloth); PX_RELEASE(rigid); PX_RELEASE(scene); }
    } owner;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    owner.scene=sdk.createScene(desc);
    owner.cloth=sdk.createDeformableSurface(context);
#else
    owner.scene=PxCreateVulkanScene(sdk,desc,context);
    owner.cloth=PxCreateVulkanDeformableSurface(sdk,context);
#endif
    const PxTransform overlap(PxVec3(.25f,.25f,-.234375f));
    const PxTransform apart(PxVec3(.25f,.25f,-.734375f));
    const bool filtered=edit<Edit::Initial;
    const bool dynamic=(mode&4)==0;
    const bool late=edit==Edit::Late;
    auto* driver=dynamic?sdk.createRigidDynamic(overlap):nullptr;
    owner.rigid=dynamic?static_cast<PxRigidActor*>(driver):sdk.createRigidStatic(overlap);
    if(!owner.scene || !owner.cloth || !owner.rigid) return false;
    auto& scene=*owner.scene;
    auto& cloth=*owner.cloth;
    auto& rigid=*owner.rigid;
    PxVec4 state[9];
    if(!setupPinnedSurface(sdk,cloth,scene,mode,state,1) || !transfer(context,cloth,state,true,3)) return false;
    const float wake=1.f/64.f;
    if(driver)
    {
        driver->setMass(.75f);
        driver->setMassSpaceInertiaTensor(PxVec3(.25f,.375f,.5f));
        driver->setSleepThreshold(.25f);
        driver->setWakeCounter(wake);
    }
    auto* mat=sdk.createMaterial(.3f,.2f,0.f);
    if(!mat) return false;
    auto* shape=owner.shape=sdk.createShape(PxSphereGeometry(.25f),*mat,true);
    mat->release();
    if(!shape || !rigid.attachShape(*shape)) return false;
    const PxU32 notify=(mode&2)?1u:0u;
    shape->setSimulationFilterData(PxFilterData(filtered?(edit==Edit::Suppress?2:1):0,notify,0,0));
    if(!late && !scene.addActor(rigid)) return false;
    cloth.setSleepThreshold(.25f);
    cloth.setSettlingThreshold(.25f);
    cloth.setSettlingDamping(0.f);
    cloth.setWakeCounter(wake);
    out.mode=mode;
    out.scenario=PxU32(edit);
    out.updates=0;
    for(PxU32 f=0;f<16;++f)
    {
        out.frame=f;
        out.field=0;
        if(f==7 && (filtered || late))
        {
            if(filtered) shape->setSimulationFilterData(PxFilterData(0,notify,0,0));
            if(late && !scene.addActor(rigid)) return false;
            cloth.setWakeCounter(.4f);
            if(driver) driver->wakeUp();
        }
        if(f==9)
        {
            if(edit==Edit::Separate) rigid.setGlobalPose(apart);
            if(edit==Edit::Reinsert) scene.removeActor(rigid);
            if(edit==Edit::Reuse) rigid.detachShape(*shape);
        }
        if(f==11)
        {
            if(edit==Edit::Separate) rigid.setGlobalPose(overlap);
            if(edit==Edit::Reset && !scene.resetFiltering(rigid)) return false;
            if(edit==Edit::Reinsert && !scene.addActor(rigid)) return false;
            if(edit==Edit::Reuse && !rigid.attachShape(*shape)) return false;
        }
        const bool live=driver && driver->getScene();
        const float before[]={cloth.getWakeCounter(),float(cloth.isSleeping()),
                              driver?driver->getWakeCounter():0.f,float(live && driver->isSleeping())};
        if(!out.add(before,sizeof(before))) return false;
        PxU32 status=0;
        if(!scene.simulate(1.f/128.f) || !scene.fetchResults(true,&status) || status ||
           !transfer(context,cloth,state,false,3)) return false;
        for(PxU32 i=0;i<9;i+=3) if(!out.add(state+i,48)) return false;
        const auto b=cloth.getWorldBounds(1.f);
        const float extra[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                             cloth.getWakeCounter(),float(cloth.isSleeping())};
        if(!b.isValid() || b.isEmpty() || !out.add(extra,sizeof(extra))) return false;
        const auto x=rigid.getGlobalPose();
        const auto v=driver?driver->getLinearVelocity():PxVec3(0.f);
        const auto w=driver?driver->getAngularVelocity():PxVec3(0.f);
        const float data[]={x.p.x,x.p.y,x.p.z,x.q.x,x.q.y,x.q.z,x.q.w,v.x,v.y,v.z,w.x,w.y,w.z,
                            driver?driver->getWakeCounter():0.f,float(live && driver->isSleeping())};
        const float calls[]={float(events.found),float(events.lost)};
        if(!out.add(data,sizeof(data)) || !out.add(calls,sizeof(calls))) return false;
    }
    return true;
}
#endif


#if defined(TEST_FEM_DRIVER_SLEEP) || defined(TEST_FEM_DRIVER_SHAPE) || defined(TEST_FEM_DRIVER_STRETCH)
// An exactly satisfied anchor starts with both actors at rest. Allow the
// island time to sleep before changing either endpoint through public APIs.
enum class DriverEdit { MovePin, Release, Velocity, BodyPose, MassPose, Kinematic, ClothWake, Retarget };

bool driverSleep(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,Recorder& out,PxU32 mode,DriverEdit edit)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.gravity=PxVec3(0.f);
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#if defined(TEST_FEM_DRIVER_STRETCH) && defined(TEST_FEM_DRIVER_EVERY)
    if(mode&1) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
#endif
    struct Owner
    {
        PxScene* scene=nullptr;
        PxDeformableSurface* cloth=nullptr;
        PxRigidDynamic* rigid=nullptr;
        PxDeformableAttachment* pin=nullptr;
        ~Owner(){ PX_RELEASE(pin); PX_RELEASE(cloth); PX_RELEASE(rigid); PX_RELEASE(scene); }
    } owner;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    owner.scene=sdk.createScene(desc);
    owner.cloth=sdk.createDeformableSurface(context);
#else
    owner.scene=PxCreateVulkanScene(sdk,desc,context);
    owner.cloth=PxCreateVulkanDeformableSurface(sdk,context);
#endif
    const PxTransform start(PxVec3(-.001953125f,0,0));
    owner.rigid=sdk.createRigidDynamic(start);
    if(!owner.scene || !owner.cloth || !owner.rigid) return false;
    auto& scene=*owner.scene;
    auto& cloth=*owner.cloth;
    auto& rigid=*owner.rigid;
    PxVec4 state[9];
    if(!setupPinnedSurface(sdk,cloth,scene,mode&3,state,1) || !transfer(context,cloth,state,true,3)) return false;
    rigid.setMass(.75f);
    rigid.setMassSpaceInertiaTensor(PxVec3(.25f,.375f,.5f));
    rigid.setSleepThreshold(.25f);
    rigid.setWakeCounter(1.f/64.f);
#if defined(TEST_FEM_DRIVER_SHAPE) || defined(TEST_FEM_DRIVER_STRETCH)
    // Its mass properties and all forces are identical to the shapeless case.
    auto* material=sdk.createMaterial(0.f,0.f,0.f);
    auto* shape=material?PxRigidActorExt::createExclusiveShape(rigid,PxSphereGeometry(.125f),*material):nullptr;
    PX_RELEASE(material);
    if(!shape) return false;
    shape->setLocalPose(PxTransform(PxVec3(0,0,2)));
#endif
    if(!scene.addActor(rigid)) return false;
    owner.pin=anchorSurface(sdk,cloth,mode&3,&rigid);
    if(!owner.pin) return false;
    cloth.setSleepThreshold(.25f);
    cloth.setSettlingThreshold(.25f);
    cloth.setSettlingDamping(0.f);
    cloth.setWakeCounter(1.f/64.f);
    out.mode=mode;
    out.scenario=PxU32(edit);
    out.updates=0;
    const PxTransform bump(PxVec3(0,0,.0078125f));
#ifdef TEST_FEM_DRIVER_STRETCH
    const PxTransform target(PxVec3(.001953125f+((mode&8)?.0625f:-.0625f),0,0));
#else
    const PxTransform target(PxVec3(.001953125f,0,.0078125f));
#endif
    for(PxU32 f=0;f<16;++f)
    {
        out.frame=f;
        out.field=0;
        if(f==7)
        {
#ifdef TEST_FEM_DRIVER_STRETCH
            PxDeformableSurfaceMaterial* membrane=nullptr;
            if(cloth.getShape()->getDeformableSurfaceMaterials(&membrane,1)!=1 || !membrane) return false;
            membrane->setYoungsModulus((mode&4)?4096.f:256.f);
#endif
            switch(edit)
            {
                case DriverEdit::MovePin: owner.pin->updatePose(target); break;
                case DriverEdit::Release: PX_RELEASE(owner.pin); break;
                case DriverEdit::Velocity: rigid.setLinearVelocity(PxVec3(0,0,.125f)); break;
                case DriverEdit::BodyPose: rigid.setGlobalPose(start*bump); break;
                case DriverEdit::MassPose: rigid.setCMassLocalPose(bump); rigid.wakeUp(); break;
                case DriverEdit::Kinematic:
                    rigid.setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
                    rigid.setKinematicTarget(start*bump);
                    break;
                case DriverEdit::ClothWake: rigid.setGlobalPose(start*bump,false); cloth.setWakeCounter(.4f); break;
                case DriverEdit::Retarget: rigid.setCMassLocalPose(bump); owner.pin->updatePose(PxTransform(-start.p)); break;
            }
        }
        if(f==10 && edit==DriverEdit::Kinematic)
        {
            rigid.setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,false);
            rigid.setLinearVelocity(PxVec3(0,0,-.125f));
        }
        const float before[]={cloth.getWakeCounter(),float(cloth.isSleeping()),rigid.getWakeCounter(),float(rigid.isSleeping())};
        if(!out.add(before,sizeof(before))) return false;
        PxU32 status=0;
        if(!scene.simulate(1.f/128.f) || !scene.fetchResults(true,&status) || status ||
           !transfer(context,cloth,state,false,3)) return false;
        for(PxU32 i=0;i<9;i+=3) if(!out.add(state+i,48)) return false;
        const auto b=cloth.getWorldBounds(1.f);
        const float extra[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                             cloth.getWakeCounter(),float(cloth.isSleeping())};
        if(!b.isValid() || b.isEmpty() || !out.add(extra,sizeof(extra))) return false;
        const auto x=rigid.getGlobalPose();
        const auto v=rigid.getLinearVelocity(),w=rigid.getAngularVelocity();
        const float data[]={x.p.x,x.p.y,x.p.z,x.q.x,x.q.y,x.q.z,x.q.w,v.x,v.y,v.z,w.x,w.y,w.z,
                            rigid.getWakeCounter(),float(rigid.isSleeping())};
        if(!out.add(data,sizeof(data))) return false;
    }
    return true;
}
#endif

int run(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,FILE* file)
{
    Recorder out{file};
#ifdef TEST_FEM_FILTER_LIFETIME
    for(PxU32 mode=0;mode<8;++mode)
        for(Edit edit:{Edit::Kill,Edit::Suppress,Edit::Reset,Edit::Separate,
                       Edit::Reinsert,Edit::Reuse,Edit::Initial,Edit::Late})
            if(!filterLifetime(sdk,context,cpu,out,mode,edit)) return 1;
    if(out.index!=66560 || std::ftell(file)!=266240) return 1;
#elif defined(TEST_FEM_DRIVER_STRETCH)
    for(PxU32 mode=0;mode<16;++mode)
        if(!driverSleep(sdk,context,cpu,out,mode,DriverEdit::MovePin)) return 1;
    if(out.index!=16128 || std::ftell(file)!=64512) return 1;
#elif defined(TEST_FEM_DRIVER_SLEEP) || defined(TEST_FEM_DRIVER_SHAPE)
    for(PxU32 mode=0;mode<4;++mode)
        for(DriverEdit edit:{DriverEdit::MovePin,DriverEdit::Release,DriverEdit::Velocity,DriverEdit::BodyPose,
                             DriverEdit::MassPose,DriverEdit::Kinematic,DriverEdit::ClothWake,DriverEdit::Retarget})
            if(!driverSleep(sdk,context,cpu,out,mode,edit)) return 1;
    if(out.index!=32256 || std::ftell(file)!=129024) return 1;
#elif defined(TEST_FEM_TRANSITION_SELF)
    for(PxU32 mode:{1u,3u,5u,7u})
        for(PxU32 change=1;change<=3;++change)
            if(!test(sdk,context,cpu,out,mode|(change<<3),Case::SelfPair)) return 1;
    if(out.index!=25280 || std::ftell(file)!=101120) return 1;
#elif defined(TEST_FEM_TRANSITION_SLEEP)
    for(PxU32 mode=4;mode<16;++mode)
        for(Case kind:{Case::WithSurface,Case::WithVolume})
            if(!test(sdk,context,cpu,out,mode,kind)) return 1;
    if(out.index!=36656 || std::ftell(file)!=146624) return 1;
#elif defined(TEST_FEM_LATE_SLEEP)
    for(PxU32 mode:{4u,5u,6u,7u,12u,13u,14u,15u})
        if(!test(sdk,context,cpu,out,mode,Case::Impact)) return 1;
    if(out.index!=9472 || std::ftell(file)!=37888) return 1;
#elif defined(TEST_FEM_DETACHED_SLEEP)
    for(PxU32 mode:{0u,1u,2u,3u,8u,9u,10u,11u})
        for(Case kind:{Case::MovePin,Case::ReleasePin})
            if(!test(sdk,context,cpu,out,mode,kind,0,true)) return 1;
    if(out.index!=15872 || std::ftell(file)!=63488) return 1;
#elif defined(TEST_FEM_ANCHOR_SLEEP)
    for(PxU32 mode=0;mode<8;++mode)
    {
        for(Case kind:{Case::MovePin,Case::ReleasePin})
            if(!test(sdk,context,cpu,out,mode,kind)) return 1;
        if(mode<4 && !test(sdk,context,cpu,out,mode,Case::RemoveRigid)) return 1;
        if((mode==2 || mode==3) && !test(sdk,context,cpu,out,mode,Case::ReleaseTetra)) return 1;
    }
    if(out.index!=24576 || std::ftell(file)!=98304) return 1;
#else
    for(PxU32 mode=0;mode<4;++mode)
        for(Case kind:{Case::Alone,Case::Static,Case::Dynamic,Case::Impact,Case::DisableSleep,Case::WithSurface,Case::WithVolume})
            if(!test(sdk,context,cpu,out,mode,kind)) return 1;
    for(PxU32 mode=0;mode<2;++mode)
        for(PxU32 updates:{0u,2u,4u})
            for(Case kind:{Case::Scan,Case::Initial})
                if(!test(sdk,context,cpu,out,mode,kind,updates)) return 1;
    if(out.index!=49024 || std::ftell(file)!=196096) return 1;
#endif
#ifndef TEST_CUDA
    if(std::fgetc(file)!=EOF || std::ferror(file)) return 1;
    std::printf("FEM sleep and bounds %u/%u above 1e-5 max %.9g\n",out.over,out.index,out.peak);
#endif
    return out.over?2:0;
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
    int result=ok && sdk && cpu && !fopen_s(&file,argv[1],access)?run(*sdk,*ctx,*cpu,file):1;
    if(file && std::fclose(file)) result=1;
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    base->release();
    return result;
}
