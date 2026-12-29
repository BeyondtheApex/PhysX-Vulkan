// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include <PxVulkanDeformableSurface.h>
#include "RegressionDevice.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
using namespace physx;
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable:4505)
#endif
#include "SurfacePinCases.h"
#include "SurfaceSelfCases.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif
namespace {
using U=PxU32;
using BodyFlag=PxDeformableBodyFlag;
using Field=PxDeformableSurfaceDataFlag;
using State=std::array<PxVec4,18>;
#define CHECK(expr) do{if(!(expr)){std::fprintf(stderr,"failed line %u: %s\n",unsigned(__LINE__),#expr);return false;}}while(0)
struct Errors final:PxErrorCallback {
    bool failed=false,expect=false;
    void reportError(PxErrorCode::Enum code,const char* msg,const char*,int) override {
        if(expect && code==PxErrorCode::eINTERNAL_ERROR && msg && std::strstr(msg,"Vulkan surface contact capacity exceeded.")){
            expect=false;return;
        }
        failed=true;std::fprintf(stderr,"physx-error %d %s\n",int(code),msg?msg:"");
    }
} errors;
struct World {
    PxScene* scene=nullptr;
    PxDeformableSurface* a[2]={};
    PxRigidStatic* obstacle=nullptr;
    State state[2]={};
    U n=0,demand=0;
    World(){for(auto& bank:state)bank.fill(PxVec4(0.f));}
    ~World(){PX_RELEASE(obstacle);PX_RELEASE(a[1]);PX_RELEASE(a[0]);PX_RELEASE(scene);}
    bool transfer(U actor,bool up){
        auto p=state[actor].data();PxVulkanSurfaceHostData data={p,p+n,p+2*n,n};
        return up?PxUploadVulkanSurfaceData(*a[actor],data,Field::eALL):PxDownloadVulkanSurfaceData(*a[actor],data,Field::eALL);
    }
    bool sample(FILE* raw,U family,U mode,U test,U tick,U live,bool overflow=false){
        errors.expect=overflow;
        U code=0;
        CHECK(scene->simulate(1.f/64.f));
        if((tick&1)==0)CHECK(scene->fetchResults(true,&code));
        else {
            const PxContactPairHeader* pairs=nullptr;
            U count=0;
            CHECK(scene->fetchResultsStart(pairs,count,true));
            scene->fetchResultsFinish(&code);
        }
        PxSimulationStatistics stats;
        scene->getSimulationStatistics(stats);
        demand=stats.gpuDynamicsMemoryConfigStatistics.deformableSurfaceContacts;
        if(errors.failed || errors.expect || code!=(overflow?U(PxErrorCode::eINTERNAL_ERROR):0)){
            std::fprintf(stderr,"unexpected error code=%u expectedOverflow=%d demand=%u\n",code,int(overflow),demand);
            return false;
        }
        CHECK(std::fprintf(raw,"%u,%u,%u,%u,%u,%u,%u\n",family,mode,test,tick,live,code,demand)>0);
        for(U i=0;i<live;i++){
            CHECK(transfer(i,false));
            for(U j=0;j<3*n;j++)CHECK(state[i][j].isFinite());
        }
        return true;
    }
};
// Start in a group with two surfaces, then remove the remote actor.
// The remaining six vertices form two close triangles. Enabling self
// collision or bringing back a second cloth must produce real contact.
bool switching(PxPhysics& sdk,PxVulkanContext& gpu,PxCpuDispatcher& dispatcher,U mode,FILE* file){
    State disabled[16];
    for(U test=0;test<3;test++){
        PxSceneDesc desc(sdk.getTolerancesScale());
        setupSelfScene(desc,mode);
        desc.cpuDispatcher=&dispatcher;
        desc.filterShader=PxDefaultSimulationFilterShader;
        desc.flags|=PxSceneFlag::eDISABLE_SLEEPING;
        if(mode&4)desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
        World w;
        w.n=6;
        CHECK((w.scene=PxCreateVulkanScene(sdk,desc,gpu))!=nullptr);
        for(U i=0;i<2;i++){
            CHECK((w.a[i]=PxCreateVulkanDeformableSurface(sdk,gpu))!=nullptr);
            CHECK(setupSelf(sdk,*w.a[i],*w.scene,mode,w.state[i].data(),0));
            w.a[i]->setDeformableBodyFlag(BodyFlag::eDISABLE_SELF_COLLISION,true);
            if(i)for(U k=0;k<w.n;k++)w.state[i][k].x+=8.f;
            CHECK(w.transfer(i,true));
        }
        const State initial=w.state[0];
        U live=2;
        float peakMotion=0;
        for(U tick=0;tick<16;tick++){
            if(tick==2){w.scene->removeActor(*w.a[1]);live=1;}
            if(tick==4 || tick==9){
                w.state[0]=initial;
                CHECK(w.transfer(0,true));
                const bool on=test==1 && tick==4;
                w.a[0]->setDeformableBodyFlag(BodyFlag::eDISABLE_SELF_COLLISION,!on);
                CHECK(w.a[0]->getDeformableBodyFlags().isSet(BodyFlag::eDISABLE_SELF_COLLISION)!=on);
            }
            if(test==2 && tick==7){
                CHECK(w.scene->addActor(*w.a[1]));
                w.state[1]=initial;
                for(U k=0;k<w.n;k++){w.state[1][k].x+=.0625f;w.state[1][k].z+=.015625f;}
                CHECK(w.transfer(1,true));live=2;
            }
            if(test==2 && tick==12){w.scene->removeActor(*w.a[1]);live=1;}
            CHECK(w.sample(file,0,mode,test,tick,live));
            if(!test){disabled[tick]=w.state[0];CHECK(w.demand==0);}
            float delta=0;
            for(U i=0;i<w.n;i++)
                delta=std::max(delta,(disabled[tick][i]-w.state[0][i]).magnitude());
            if(test==1 && tick>=9)CHECK(delta<1.e-5f);
            peakMotion=std::max(peakMotion,delta);
        }
        if(test)CHECK(w.demand>0 && peakMotion>1.e-5f);
    }
    return true;
}
// The exact rigid-row capacity must succeed. One missing slot must
// report real demand, preserve the previous publication, and recover.
bool rollback(PxPhysics& sdk,PxVulkanContext& gpu,PxCpuDispatcher& dispatcher,U mode,U kind,FILE* file){
    const U slots=kind==24?5:4;
    State control={};
    for(U trial=0;trial<3;trial++){
        PxSceneDesc d(sdk.getTolerancesScale());
        d.cpuDispatcher=&dispatcher;d.filterShader=PxDefaultSimulationFilterShader;
        setupPinnedSurfaceScene(d,mode,kind);
        d.gpuDynamicsConfig.maxDeformableSurfaceContacts=slots-(trial==2?0u:1u);
        d.flags|=PxSceneFlag::eDISABLE_SLEEPING;
        CHECK(!usesSurfaceGrid(kind));
        World w;w.n=3;
        CHECK((w.scene=PxCreateVulkanScene(sdk,d,gpu))!=nullptr);
        for(U i=0;i<2;i++){
            CHECK((w.a[i]=PxCreateVulkanDeformableSurface(sdk,gpu))!=nullptr);
            CHECK(setupPinnedSurface(sdk,*w.a[i],*w.scene,mode,w.state[i].data(),kind));
            if(i)for(U j=0;j<3;j++)w.state[i][j].x+=4.f;
            CHECK(w.transfer(i,true));
        }
        CHECK((w.obstacle=addSurfaceObstacle(sdk,*w.scene,mode&~6u,kind))!=nullptr);
        const PxTransform nearPose=w.obstacle->getGlobalPose(),away(PxVec3(-2.f,0,0));
        w.obstacle->setGlobalPose(away);
        CHECK(w.sample(file,kind,mode,trial,0,2));
        w.scene->removeActor(*w.a[1]);
        CHECK(w.sample(file,kind,mode,trial,1,1));
        if(trial){
            State before=w.state[0];
            w.obstacle->setGlobalPose(nearPose);
            CHECK(w.sample(file,kind,mode,trial,2,1,trial==1));
            CHECK(w.demand==slots);
            if(trial==2){
                float response=0;
                for(U i=0;i<w.n;i++)response=std::max(response,(control[i]-w.state[0][i]).magnitude());
                CHECK(response>1.e-5f);
                continue;
            }
            CHECK(std::memcmp(before.data(),w.state[0].data(),3*w.n*sizeof(PxVec4))==0);
            w.obstacle->setGlobalPose(away);
        }
        CHECK(w.sample(file,kind,mode,trial,3,1));
        if(!trial)control=w.state[0];
        else for(U i=0;i<3*w.n;i++)CHECK((control[i]-w.state[0][i]).magnitude()<1.e-5f);
    }
    std::printf("rollback,%u,%u,%u\n",kind,mode,slots);
    return true;
}
}
int main(int argc,char** argv){
    if(!regressionDevice::parse(argc,argv,2))return 1;
    PxDefaultAllocator allocator;
    auto* base=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!base)return 1;
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*base,PxTolerancesScale());
    regressionDevice::config.enableValidation=true;
    auto* gpu=PxCreateVulkanContext(*base,regressionDevice::config);
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    FILE* file=nullptr;
    bool ok=sdk && gpu && cpu && !fopen_s(&file,argv[1],"wx");
    if(ok){
        regressionDevice::report(*gpu);
        ok=std::fprintf(file,"geometry,mode,test,tick,active,error,peak_demand\n")>0;
        for(U mode:{0u,1u,6u,7u}){
            if(!ok)break;
            ok=switching(*sdk,*gpu,*cpu,mode,file);
        }
        for(U mode:{0u,1u}){
            if(!ok)break;
            ok=rollback(*sdk,*gpu,*cpu,mode,15,file) && rollback(*sdk,*gpu,*cpu,mode,24,file);
        }
    }
    if(file && std::fclose(file))ok=false;
    PX_RELEASE(cpu);PX_RELEASE(gpu);PX_RELEASE(sdk);PX_RELEASE(base);
    return ok && !errors.failed?0:2;
}
