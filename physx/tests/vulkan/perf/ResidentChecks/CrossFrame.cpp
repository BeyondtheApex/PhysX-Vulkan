// SPDX-License-Identifier: Apache-2.0
#include "Check.h"
#include "RegressionAllocation.h"
#include <algorithm>
#include <mutex>
#include <vector>

using namespace physx;
namespace {
constexpr PxU32 count=4097, prefix=48, bytes=prefix+16+208*count+32;
enum Mode : PxU32 { Solve=0, DetectOnly=1, Report=2 };
constexpr PxU8 poison=0xad;

struct Events final : PxSimulationEventCallback {
    struct Row { bool seen=false; PxContactPairPoint point{}; };
    std::vector<Row> rows=std::vector<Row>(count);
    std::mutex mutex;
    bool valid=true;
    PxU32 mode=Solve;
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,const PxU32) override {}
    static PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                                PxPairFlags& pairs,const void*,PxU32) {
        const PxU32 m=a.word0|b.word0;
        pairs=PxPairFlag::eDETECT_DISCRETE_CONTACT;
        if(m!=DetectOnly) pairs|=PxPairFlag::eSOLVE_CONTACT;
        if(m!=Solve) pairs|=PxPairFlag::eNOTIFY_TOUCH_FOUND|PxPairFlag::eNOTIFY_TOUCH_PERSISTS;
        if(m==Report) pairs|=PxPairFlag::eNOTIFY_CONTACT_POINTS;
        return PxFilterFlag::eDEFAULT;
    }
    void onContact(const PxContactPairHeader& h,const PxContactPair* pair,PxU32 n) override {
        std::lock_guard<std::mutex> guard(mutex);
        if(mode==Solve || n!=1 || !h.actors[0] || !h.actors[1]) { valid=false; return; }
        const size_t tag=size_t(h.actors[0]->userData)|size_t(h.actors[1]->userData);
        if(!tag || tag>count || rows[tag-1].seen) { valid=false; return; }
        auto& row=rows[tag-1];
        row.seen=true;
        if(mode==Report && (pair->contactCount!=1 || pair->extractContacts(&row.point,1)!=1)) {
            row.seen=false;
            valid=false;
        }
    }
};

struct World {
    PxScene* scene=nullptr;
    PxMaterial* material=nullptr;
    PxRigidStatic* slab=nullptr;
    PxShape* floorShape=nullptr;
    std::vector<PxRigidDynamic*> actors;
    ~World(){
        PX_RELEASE(scene);
        for(auto*& a:actors) PX_RELEASE(a);
        PX_RELEASE(slab);
        PX_RELEASE(material);
    }
};
struct Stream {
    RegressionAllocation current,pending,rejected;
    VkSemaphore signal=VK_NULL_HANDLE;
    VkDevice device=VK_NULL_HANDLE;
    ~Stream() {
        if(signal) {
            vkDeviceWaitIdle(device);
            vkDestroySemaphore(device,signal,nullptr);
        }
    }
    bool init(PxVulkanContext& ctx) {
        const auto d=PxGetVulkanDevice(ctx);
        device=d.device;
        VkSemaphoreCreateInfo info={};
        info.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        return current.init(d,bytes,true,true) && pending.init(d,bytes,true,true) &&
               rejected.init(d,bytes,true,true) && vkCreateSemaphore(device,&info,nullptr,&signal)==VK_SUCCESS;
    }
};
bool guards(const PxU8* data,PxU32 length) {
    for(PxU32 i=0;i<prefix;++i) if(data[i]!=poison) return false;
    for(PxU32 i=prefix+length;i<bytes;++i) if(data[i]!=poison) return false;
    return true;
}
bool check(World& w,Events& events,Stream& stream,PxU32 live,PxU32& positive) {
    const auto* data=static_cast<const PxU8*>(stream.current.mapped);
    const auto* base=data+prefix;
    const auto& h=*reinterpret_cast<const PxVulkanContactHeader*>(base);
    const PxU32 wanted=16+208*live;
    if(h.status || h.pairCount!=live || h.requiredBytes!=wanted || h.reserved || !guards(data,wanted)) return false;
    const auto* pairs=reinterpret_cast<const PxVulkanContactPair*>(base+16);
    std::vector<PxU8> seen(count);
    for(PxU32 j=0;j<live;++j) {
        const auto& p=pairs[j];
        const PxU32 off=16+64*live+144*j;
        if(p.nbContacts!=1 || p.nbPatches!=1 || p.pointStride!=16 || p.contactPatches!=off ||
           p.contactPoints!=off+64 || p.contactForces!=off+80 || p.frictionPatches!=off+84 ||
           p.actor1!=PxU64(size_t(w.slab))) return false;
        PxContact point;
        PxFrictionPatch friction;
        PxReal force;
        std::memcpy(&point,base+p.contactPoints,sizeof(point));
        std::memcpy(&force,base+p.contactForces,sizeof(force));
        std::memcpy(&friction,base+p.frictionPatches,sizeof(friction));
        if(!point.contact.isFinite() || !PxIsFinite(point.separation) || !PxIsFinite(force) || force<0 ||
           friction.anchorCount>2 || (events.mode==DetectOnly && (force!=0 || friction.anchorCount))) return false;
        if(force>0) ++positive;
        const float x=point.contact.x,z=point.contact.z;
        if(x<-.25f || z<-.25f || x>64.f || z>65.f) return false;
        const PxU32 ix=PxU32(x+.5f),iz=PxU32(z+.5f),idx=64*iz+ix;
        if(idx>=live || seen[idx] || p.actor0!=PxU64(size_t(w.actors[idx])) ||
           PxAbs(x-float(ix))>.001f || PxAbs(z-float(iz))>.001f) return false;
        seen[idx]=1;
        const auto& callback=events.rows[idx];
        if(callback.seen!=(events.mode!=Solve)) return false;
        if(events.mode==Report && (callback.point.position!=point.contact || callback.point.separation!=point.separation ||
           !callback.point.impulse.isFinite() || PxAbs(callback.point.impulse.magnitude()-force)>1.e-6f)) return false;
    }
    return events.valid;
}

bool run(PxPhysics& sdk,PxVulkanContext& ctx,PxCpuDispatcher& cpu,bool tgs,bool direct) {
    Events events;
    World w;
    Stream stream;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.gravity=PxVec3(0,-1,0);
    desc.cpuDispatcher=&cpu;
    desc.filterShader=Events::filter;
    if(!direct) desc.simulationEventCallback=&events;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_PCM|PxSceneFlag::eDISABLE_SLEEPING;
    if(direct) desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.material=sdk.createMaterial(.5f,.5f,0.f);
    w.slab=sdk.createRigidStatic(PxTransform(32.f,-.25f,32.f));
    if(!w.scene || !w.material || !w.slab || !stream.init(ctx)) return false;
    w.floorShape=PxRigidActorExt::createExclusiveShape(*w.slab,PxBoxGeometry(64.f,.25f,64.f),*w.material);
    if(!w.floorShape || !w.scene->addActor(*w.slab)) return false;
    for(PxU32 i=0;i<count;++i) {
        auto* a=sdk.createRigidDynamic(PxTransform(float(i%64),.249f,float(i/64)));
        if(!a) return false;
        w.actors.push_back(a);
        a->userData=reinterpret_cast<void*>(size_t(i+1));
        if(!PxRigidActorExt::createExclusiveShape(*a,PxSphereGeometry(.25f),*w.material) || !w.scene->addActor(*a)) return false;
    }
    constexpr PxU32 frames=22;
    PxU32 live=count,totalPositive=0;
    for(PxU32 f=0;f<frames;++f) {
        // The previous signal is deliberately not consumed until after the
        // next simulation and all manager moves. Keep detached actors alive.
        if(f==5 || f==6) w.scene->removeActor(*w.actors[--live]);
        if(f==8 || f==9) { if(!w.scene->addActor(*w.actors[live])) return false; ++live; }
        const PxU32 mode=direct ? Solve : f>=11 && f<=12 ? DetectOnly : f>=15 && f<=17 ? Report : Solve;
        if(events.mode!=mode) {
            events.mode=mode;
            w.floorShape->setSimulationFilterData(PxFilterData(mode,0,0,0));
            if(!w.scene->resetFiltering(*w.slab)) return false;
        }
        for(auto& event:events.rows) event.seen=false;
        PxU32 error=0;
        std::printf("STEP direct=%d frame=%u live=%u mode=%u\n",int(direct),f,live,mode);
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&error) || error) return false;
        const PxU32 wanted=16+208*live;
        PxVulkanContactRead r;
        r.byteOffset=prefix;
        r.data=stream.rejected.buffer;
        r.dataBytes=prefix+wanted-1;
        r.maxPairs=live-1;
        if(f) r.wait=stream.signal;
        std::memset(stream.rejected.mapped,poison,bytes);
        if(PxCopyVulkanContactData(*w.scene,ctx,r)) return false;
        const auto* reject=static_cast<const PxU8*>(stream.rejected.mapped);
        const auto& h=*reinterpret_cast<const PxVulkanContactHeader*>(reject+prefix);
        if(h.status!=3 || h.pairCount!=live || h.requiredBytes!=wanted || h.reserved || !guards(reject,16)) return false;
        if(f && std::memcmp(stream.pending.mapped,stream.current.mapped,bytes)) return false;
        r.wait=VK_NULL_HANDLE;
        r.maxPairs=live;
        r.dataBytes=prefix+wanted;
        r.data=stream.current.buffer;
        std::memset(stream.current.mapped,poison,bytes);
        PxU32 positive=0;
        if(!PxCopyVulkanContactData(*w.scene,ctx,r) || !check(w,events,stream,live,positive)) return false;
        std::printf("SNAPSHOT pairs=%u positive=%u bytes=%u\n",live,positive,wanted);
        totalPositive+=positive;
        if(f+1<frames) {
            r.data=stream.pending.buffer;
            r.signal=stream.signal;
            r.includeModified=false;
            std::memset(stream.pending.mapped,poison,bytes);
            if(!PxCopyVulkanContactData(*w.scene,ctx,r)) return false;
        }
    }
    return totalPositive!=0;
}
}
int main(int argc,char** argv) {
    if(!options(argc,argv,3) || (std::strcmp(argv[1],"pgs") && std::strcmp(argv[1],"tgs")) ||
       (std::strcmp(argv[2],"direct") && std::strcmp(argv[2],"mirror"))) return 2;
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    const bool ok=sdk && cpu && ctx && run(*sdk,*ctx,*cpu,!std::strcmp(argv[1],"tgs"),!std::strcmp(argv[2],"direct"));
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    foundation->release();
    std::printf("RESULT solver=%s scene=%s success=%d sdkErrors=%d\n",argv[1],argv[2],int(ok),int(errors.failed.load()));
    return ok && !errors.failed?0:1;
}
