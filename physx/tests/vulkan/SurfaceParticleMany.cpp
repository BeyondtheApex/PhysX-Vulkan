// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#else
#include <PxVulkanDeformableSurface.h>
#include <PxVulkanParticleBuffer.h>
#include "RegressionDevice.h"
#include "PxVulkanDevice.h"
#endif
#include <cstdio>
#include <algorithm>
#include <chrono>
#include <cstring>
using namespace physx;
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable:4505) // The shared header also defines static obstacle cases.
#endif
#include "SurfacePinCases.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace {
#ifdef TEST_PARTICLE_ROUTING
constexpr bool routing=true;
#else
constexpr bool routing=false;
#endif
constexpr PxU32 count=512,modes=routing?8:24,frames=4,words=44+16*count;
constexpr long caseBytes=long(sizeof(float)*words*frames);
struct Errors final : PxDefaultErrorCallback
{
    bool expected=false,failed=false;
    void reportError(PxErrorCode::Enum code,const char* message,const char* path,int line) override
    {
        if(expected && code==PxErrorCode::eINTERNAL_ERROR &&
           std::strstr(message,"Vulkan surface contact capacity exceeded."))
        {
            expected=false;
            return;
        }
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        PxDefaultErrorCallback::reportError(code,message,path,line);
    }
};
#include "InstalledClient/ParticleIO.h"
struct World
{
    PxScene* scene;
    PxDeformableSurface* actor;
    PxPBDParticleSystem* system;
#ifdef TEST_CUDA
    PxParticleBuffer* user;
#else
    PxVulkanParticleBuffer* user;
#endif
    PxPBDMaterial* material;
    PxPBDParticleSystem* next=nullptr;
#ifdef TEST_CUDA
    PxParticleBuffer* second=nullptr;
#else
    PxVulkanParticleBuffer* second=nullptr;
#endif
    ~World() { PX_RELEASE(next); PX_RELEASE(second); PX_RELEASE(actor); PX_RELEASE(system); PX_RELEASE(user); PX_RELEASE(material); PX_RELEASE(scene); }
};
struct Results
{
    PxU32 checked=0,over=0;
    float maximum=0;
    bool sample(FILE* file,PxU32 mode,PxU32 frame,const PxVec4* state,const Particles& data,const Particles& more,const World& world)
    {
        const auto b=world.actor->getWorldBounds(1.f);
        if(b.isEmpty() || !b.isValid()) return false;
        const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
            world.actor->getWakeCounter(),float(world.actor->isSleeping())};
        float record[words];
        static_assert(sizeof(record)==(9+4*count)*sizeof(PxVec4)+sizeof(stats),"Frame layout");
        std::memcpy(record,state,9*sizeof(PxVec4));
        std::memcpy(record+36,data.position,sizeof(data.position));
        std::memcpy(record+36+4*count,data.velocity,sizeof(data.velocity));
        std::memcpy(record+36+8*count,more.position,sizeof(more.position));
        std::memcpy(record+36+12*count,more.velocity,sizeof(more.velocity));
        std::memcpy(record+36+16*count,stats,sizeof(stats));
        for(float x:record) if(!PxIsFinite(x)) return false;
        checked+=words;
#ifdef TEST_CUDA
        PX_UNUSED(mode);
        PX_UNUSED(frame);
        return std::fwrite(record,sizeof(record),1,file)==1;
#else
        float reference[words];
        if(std::fread(reference,sizeof(reference),1,file)!=1) return false;
        for(PxU32 i=0;i<words;++i)
        {
            if(!PxIsFinite(reference[i])) return false;
            const float error=PxAbs(record[i]-reference[i]);
            maximum=PxMax(maximum,error);
            if(error>1.e-5f && ++over<=10)
                std::printf("mode=%u frame=%u slot=%u got=%.9g expected=%.9g\n",mode,frame,i,record[i],reference[i]);
        }
        return true;
#endif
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

bool run(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,FILE* file,PxU32 trial,Results& results,Errors& errors,PxU32 live=0)
{
    // In the standard test the first 16 modes vary side, friction and contact count. The last
    // eight hold the geometry fixed and switch broad-phase membership.
    const PxU32 mode=!routing && trial<16?trial:8+(trial&1);
    const bool before=trial==16 || trial==17;
    const bool after=trial>=18 && trial<22;
    const auto disabled=PxParticleFlag::eDISABLE_RIGID_COLLISION;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=floorFilter;
    setupPinnedSurfaceScene(desc,mode,6);
#ifndef TEST_CUDA
    if(!live && (trial==8 || trial==9)) desc.gpuDynamicsConfig.maxDeformableSurfaceContacts=4;
    if(!live && trial>=modes) desc.gpuDynamicsConfig.maxDeformableSurfaceContacts=3;
#else
    PX_UNUSED(errors);
#endif
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    World world{sdk.createScene(desc),sdk.createDeformableSurface(context),sdk.createPBDParticleSystem(context),
                sdk.createParticleBuffer(count+1,&context),nullptr};
#else
    World world{PxCreateVulkanScene(sdk,desc,context),PxCreateVulkanDeformableSurface(sdk,context),
                PxCreateVulkanPBDParticleSystem(sdk,context),PxCreateVulkanParticleBuffer(sdk,count+1,context),nullptr};
#endif
    PxVec4 state[9];
    world.material=sdk.createPBDMaterial(mode&4?.2f:0.f,0,0,.1f,0,0,0,0,0);
    if(!world.actor || !world.scene || !world.system || !world.user || !world.material ||
       !setupPinnedSurface(sdk,*world.actor,*world.scene,mode,state,6) ||
       !transfer(context,*world.actor,state,true)) return false;
    auto& system=*world.system;
    if(before) system.setParticleFlag(disabled,true);
#ifdef TEST_PARTICLE_ROUTING
    const PxU32 suppressed=!live && trial>=4?(trial<6?1u:2u):0u;
    if(suppressed&1) system.setSimulationFilterData(PxFilterData(0,0,1,0));
#endif
    if(!world.scene->addActor(system)) return false;
    if(after) system.setParticleFlag(disabled,true);
    system.setSolverIterationCounts(4,1);
    system.setContactOffset(.125f);
    system.setRestOffset(.0625f);
    system.setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,true);
    Particles data={};
    data.phase[0]=data.phase[1]=system.createPhase(world.material,{});
    data.position[0]=PxVec4(.25f,.25f,mode&2?-.08203125f:.08203125f,1);
    data.position[1]=PxVec4(.625f,.25f,mode&8?.0859375f:1.f,.5f);
    data.velocity[0]=PxVec4(mode&4?-.25f:0,0,mode&2?.25f:-.25f,0);
    data.velocity[1]=PxVec4(0,0,-.125f,0);
    for(PxU32 i=2;i<count;++i)
    {
        data.position[i]=PxVec4(10.f+.25f*float(i%16),10.f+.25f*float(i/16),5,1);
        data.phase[i]=data.phase[0];
        data.velocity[i]=PxVec4(0.f);
    }
    auto& user=*world.user;
    if(!transfer(context,user,data,true)) return false;
    user.setNbActiveParticles(live?live:count);
    user.raiseFlags(PxParticleBufferFlag::eALL);
    system.addParticleBuffer(&user);
#ifdef TEST_CUDA
    world.next=sdk.createPBDParticleSystem(context);
    world.second=sdk.createParticleBuffer(count+1,&context);
#else
    world.next=PxCreateVulkanPBDParticleSystem(sdk,context);
    world.second=PxCreateVulkanParticleBuffer(sdk,count+1,context);
#endif
    if(!world.next || !world.second) return false;
#ifdef TEST_PARTICLE_ROUTING
    if(suppressed&2) world.next->setSimulationFilterData(PxFilterData(0,0,1,0));
#endif
    if(!world.scene->addActor(*world.next)) return false;
    world.next->setSolverIterationCounts(4,1);
    world.next->setContactOffset(.125f);
    world.next->setRestOffset(.0625f);
    world.next->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,true);
    Particles more=data;
    PxU32 phase=world.next->createPhase(world.material,{});
    for(auto& v:more.phase) v=phase;
    more.position[0]=PxVec4(.25f,.625f,.09375f,.75f);
    more.position[1]=PxVec4(.5f,-.015625f,mode&8?-.0859375f:1.f,.75f);
#ifdef TEST_PARTICLE_ROUTING
    // Same particle IDs in both systems. Give the remote controls different
    // inverse masses and horizontal velocities so cross-writes are observable.
    PxU32 awaitingContact=3u^suppressed;
    for(PxU32 i=2;i<count;++i)
    {
        more.position[i].w=.5f;
        more.velocity[i].x=.125f;
    }
#endif
    if(!transfer(context,*world.second,more,true)) return false;
    world.second->setNbActiveParticles(live?live:count);
    world.second->raiseFlags(PxParticleBufferFlag::eALL);
    world.next->addParticleBuffer(world.second);
    if(live)
    {
        // Same active counts and scene on both backends. Keep uploads,
        // first-use allocation, compilation and readback outside the timer.
        constexpr PxU32 warmup=12,samples=120;
        double frameTimes[samples]={};
#ifndef TEST_CUDA
        PxVulkanComputeStatistics start={};
#endif
        using namespace std::chrono;
        double total=0;
        for(PxU32 i=0;i<warmup+samples;++i)
        {
#ifndef TEST_CUDA
            if(i==warmup) start=PxGetVulkanComputeStatistics(context);
#endif
            PxU32 status=0;
            const auto begin=steady_clock::now();
            if(!world.scene->simulate(1.f/64.f) || !world.scene->fetchResults(true,&status) || status) return false;
            world.scene->fetchResultsParticleSystem();
            if(i>=warmup)
            {
                const double us=duration<double,std::micro>(steady_clock::now()-begin).count();
                total+=us;
                frameTimes[i-warmup]=us;
            }
        }
        std::sort(frameTimes,frameTimes+samples);
        std::printf("%s particles=%u samples=%u mean_us=%.3f p50_us=%.3f p95_us=%.3f",
                    mode&1?"TGS":"PGS",live*2,samples,total/samples,frameTimes[samples/2],frameTimes[113]);
#ifndef TEST_CUDA
        const auto end=PxGetVulkanComputeStatistics(context);
        const auto calls=end.submissions-start.submissions;
        const auto timed=end.timedSubmissions-start.timedSubmissions;
        std::printf(" submits=%llu timed=%llu gpu_us=%.3f wait_us=%.3f device_B=%llu mapped_B=%llu peak_device_B=%llu peak_mapped_B=%llu",
            (unsigned long long)calls,(unsigned long long)timed,
            double(end.gpuNanoseconds-start.gpuNanoseconds)/(1000*samples),
            double(end.waitNanoseconds-start.waitNanoseconds)/(1000*samples),
            (unsigned long long)end.deviceBytes,(unsigned long long)end.mappedBytes,
            (unsigned long long)end.peakDeviceBytes,(unsigned long long)end.peakMappedBytes);
        if(!calls || (PxGetVulkanDeviceCapabilities(context).timestampValidBits && calls!=timed)) return false;
#endif
        std::printf("\n");
        if(!transfer(context,*world.actor,state,false) || !transfer(context,user,data,false) ||
           !transfer(context,*world.second,more,false)) return false;
        for(PxU32 j=0;j<live;++j)
            if(!data.position[j].isFinite() || !more.position[j].isFinite() ||
               !data.velocity[j].isFinite() || !more.velocity[j].isFinite()) return false;
        for(const auto& item:state) if(!item.isFinite()) return false;
        return true;
    }
#ifndef TEST_CUDA
    if(trial>=modes)
    {
        // Four contacts exceed the three-slot budget across the two
        // systems. Neither public particle bank nor the cloth may advance.
        errors.expected=true;
        PxU32 status=0;
        if(!world.scene->simulate(1.f/64.f) || !world.scene->fetchResults(true,&status) ||
           status!=PxU32(PxErrorCode::eINTERNAL_ERROR) || errors.expected || errors.failed) return false;
        world.scene->fetchResultsParticleSystem();
        PxVec4 check[9];
        Particles a,b;
        if(!transfer(context,*world.actor,check,false) || !transfer(context,user,a,false) ||
           !transfer(context,*world.second,b,false) || std::memcmp(check,state,sizeof(state)) ||
           std::memcmp(&a,&data,sizeof(a)) || std::memcmp(&b,&more,sizeof(b))) return false;
        // Retry in this same scene against the disabled-after-add CUDA trace.
        system.setParticleFlag(disabled,true);
    }
#endif
    for(PxU32 frame=0;frame<frames;++frame)
    {
#ifdef TEST_PARTICLE_ROUTING
        // Try all four enable masks in both orders. Then suppress A or B
        // in the filter shader and toggle the other system independently.
        const PxU32 flags=trial<4?(frame^((trial&2)?3u:0u)):((frame&1)?0u:3u^suppressed);
        system.setParticleFlag(disabled,(flags&1)!=0);
        world.next->setParticleFlag(disabled,(flags&2)!=0);
        const PxVec4 old[]={data.velocity[0],data.velocity[1],more.velocity[0],more.velocity[1]};
#else
        if(frame==1 && trial>=20 && trial<modes) system.setParticleFlag(disabled,trial>=22);
        if(frame==3 && (trial==22 || trial==23)) system.setParticleFlag(disabled,false);
#endif
        PxU32 error=0;
        if(!world.scene->simulate(1.f/64.f) || !world.scene->fetchResults(true,&error) || error) return false;
        world.scene->fetchResultsParticleSystem();
        if(!transfer(context,*world.actor,state,false) || !transfer(context,user,data,false) ||
           !transfer(context,*world.second,more,false) || !results.sample(file,trial,frame,state,data,more,world)) return false;
#ifdef TEST_PARTICLE_ROUTING
        for(PxU32 bank=0;bank<2;++bank)
        {
            const auto& cloud=bank?more:data;
            for(PxU32 i=2;i<count;++i)
                if(cloud.position[i].w!=(bank?.5f:1.f) || cloud.velocity[i].x!=(bank?.125f:0.f))
                    return false;
            // Gravity alone changes velocity by -1/64 along z. A blocked
            // bank must never receive its peer's contact impulse. Both
            // nearby particles should respond on the first enabled step.
            const PxU32 bit=1u<<bank;
            const bool blocked=((suppressed|flags)&bit)!=0;
            for(PxU32 i=0;i<2;++i)
            {
                const PxVec3 change=cloud.velocity[i].getXYZ()-old[2*bank+i].getXYZ()+PxVec3(0,0,1.f/64.f);
                const bool impulse=change.magnitude()>1.e-5f;
                if((blocked && impulse) || (!blocked && (awaitingContact&bit) && !impulse))
                {
                    std::printf("route mismatch trial=%u frame=%u bank=%u particle=%u\n",trial,frame,bank,i);
                    return false;
                }
            }
            if(!blocked) awaitingContact&=~bit;
        }
#endif
    }
#ifdef TEST_PARTICLE_ROUTING
    if(awaitingContact) return false;
#endif
    return true;
}
}
int main(int argc,char** argv)
{
#ifdef TEST_CUDA
    if(argc!=2) return 1;
    constexpr auto flags="wbx";
#else
    if(!regressionDevice::parse(argc,argv,2)) return 1;
    constexpr auto flags="rb";
#endif
    const bool profile=std::strcmp(argv[1],"--profile")==0 || std::strcmp(argv[1],"--profile-checked")==0;
    PxDefaultAllocator allocator;
    Errors error;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,error);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    struct Hook final : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=context && context->contextIsValid();
#else
    regressionDevice::config.enableValidation=std::strcmp(argv[1],"--profile")!=0;
    auto* context=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(context) regressionDevice::report(*context);
    bool ok=context!=nullptr;
#endif
    FILE* file=nullptr;
    Results results;
    if(profile)
    {
        ok=ok && sdk && cpu;
#ifndef TEST_CUDA
        if(ok) PxSetVulkanComputeStatisticsEnabled(*context,true);
#endif
        for(PxU32 live : {2u,64u,count})
            for(PxU32 mode=8;ok && mode<=9;++mode)
                ok=run(*sdk,*context,*cpu,nullptr,mode,results,error,live);
#ifndef TEST_CUDA
        if(ok)
        {
            auto stats=PxGetVulkanComputeStatistics(*context);
            PxSetVulkanComputeStatisticsEnabled(*context,false);
            std::printf("Released device_B=%llu mapped_B=%llu\n",
                       (unsigned long long)stats.deviceBytes,(unsigned long long)stats.mappedBytes);
            if(stats.deviceBytes || stats.mappedBytes) ok=false;
        }
#endif
        if(cpu) cpu->release();
        if(context) context->release();
        if(sdk) sdk->release();
        foundation->release();
        return ok && !error.failed?0:1;
    }
    ok=ok && sdk && cpu && !fopen_s(&file,argv[1],flags);
    for(PxU32 mode=0;ok && mode<modes;++mode)
    {
#if !defined(TEST_CUDA) && !defined(TEST_PARTICLE_ROUTING)
        // As in ParticleBoxReference, 5.9.1 ignores the flag set before
        // insertion. Prove that discrepancy from the raw reference first,
        // then require the Vulkan result for either order to be disabled.
        if(mode==16 || mode==17)
        {
            float before[words],normal[words];
            for(PxU32 frame=0;frame<frames;++frame)
            {
                const long pos=long(frame*words*sizeof(float));
                if(std::fseek(file,long(mode)*caseBytes+pos,SEEK_SET) ||
                   std::fread(before,sizeof(before),1,file)!=1 ||
                   std::fseek(file,long(mode-8)*caseBytes+pos,SEEK_SET) ||
                   std::fread(normal,sizeof(normal),1,file)!=1 || std::memcmp(before,normal,sizeof(before))) return 1;
            }
        }
        // Always compare the same trial against its unmodified CUDA trace.
        if(std::fseek(file,long(mode)*caseBytes,SEEK_SET)) return 1;
#endif
        const PxU32 prior=results.over;
        ok=run(*sdk,*context,*cpu,file,mode,results,error);
        if(results.over!=prior) std::printf("mode %u over=%u\n",mode,results.over-prior);
        if(!ok) std::printf("failed mode=%u\n",mode);
    }
#ifndef TEST_CUDA
    ok=ok && std::fgetc(file)==EOF && !std::ferror(file);
#ifndef TEST_PARTICLE_ROUTING
    // Separate semantic control. Pre-insertion and post-insertion disabling
    // should remove the same contacts. Do not substitute this comparison
    // for the two failed stock cases above.
    Results disabled;
    for(PxU32 i=0;ok && i<2;++i)
        ok=!std::fseek(file,long(18+i)*caseBytes,SEEK_SET) &&
           run(*sdk,*context,*cpu,file,16+i,disabled,error);
    if(ok && disabled.checked==2*frames*words && !disabled.over)
        std::printf("surface-particles disable control values=%u max=%.9g\n",disabled.checked,disabled.maximum);
    else ok=false;
    Results retries;
    for(PxU32 i=0;ok && i<2;++i)
    {
        ok=!std::fseek(file,long(18+i)*caseBytes,SEEK_SET) &&
           run(*sdk,*context,*cpu,file,modes+i,retries,error);
    }
    if(ok && retries.checked==2*frames*words && !retries.over)
        std::printf("surface-particles rollback values=%u max=%.9g\n",retries.checked,retries.maximum);
    else ok=false;
#endif
#endif
    if(file && std::fclose(file)) ok=false;
    if(cpu) cpu->release();
    if(context) context->release();
    if(sdk) sdk->release();
    foundation->release();

    std::printf("%s values=%u over=%u max=%.9g\n",routing?"surface-particle-routing":"surface-particles-many",
                results.checked,results.over,results.maximum);
    if(!ok || error.failed || results.checked!=modes*frames*words) return 1;
    return results.over?2:0;
}
