// SPDX-License-Identifier: Apache-2.0
#include "SurfacePairCases.h"
#include <fstream>
#include <cmath>
static bool surfacePairScenes(PxPhysics& sdk,PxVulkanContext& context,const std::string& path,PxU32 kind,PxU32& differences)
{
    using F=PxDeformableSurfaceDataFlag;
    struct PairDispatcher : PxCpuDispatcher
    {
        void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
        PxU32 getWorkerCount() const override { return 0; }
    } dispatcher;
    static const char* files[]={"surface-pair-v1.ref","surface-pair-near-v1.ref",
                                "surface-stitch-v1.ref","surface-patch-v1.ref","surface-maskduo-v1.ref"};
    if(kind>=5) return false;
    const bool grid=kind==3,linked=kind==2 || grid,adjacent=kind!=0,masked=kind==4;
    const PxU32 n=grid?25:3,count=12*n+8;
    const char* name=files[kind];
    std::ifstream in(path.substr(0,path.find_last_of("/\\")+1)+name,std::ios::binary);
    std::ifstream suppressed;
    if(masked) suppressed.open(path.substr(0,path.find_last_of("/\\")+1)+files[1],std::ios::binary);
    if(!in || (masked && !suppressed)) return false;
    PxU32 checked=0,over=0;
    float peak=0;
    for(PxU32 mode=0;mode<(linked?256u:duoModes);++mode)
    {
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.cpuDispatcher=&dispatcher;
        desc.filterShader=PxDefaultSimulationFilterShader;
        setupDuoScene(desc,mode);
        struct World
        {
            PxScene* scene;
            PxDeformableSurface* actors[2];
            PxDeformableAttachment* link=nullptr;
            PxDeformableElementFilter* mask=nullptr;
            ~World() { PX_RELEASE(mask); PX_RELEASE(link); for(auto*& actor:actors) PX_RELEASE(actor); PX_RELEASE(scene); }
        } w{PxCreateVulkanScene(sdk,desc,context),{}};
        if(!w.scene) return false;
        PxVec4 state[75];
        PxVulkanSurfaceHostData data={state,state+n,state+2*n,n};
        for(PxU32 step=0;step<2;++step)
        {
            const PxU32 id=linked?step:step^((mode>>6)&1u);
            auto* actor=w.actors[id]=PxCreateVulkanDeformableSurface(sdk,context);
            if(!actor || !(grid?setupPatch:setupDuo)(sdk,*actor,*w.scene,mode,state,id,adjacent) ||
               !PxUploadVulkanSurfaceData(*actor,data,F::eALL)) return false;
        }
        if(w.scene->getNbDeformableSurfaces()!=2) return false;
        if(masked)
        {
            w.mask=maskDuo(sdk,w.actors,mode);
            if(!w.mask) return false;
            PxActor *a=nullptr,*b=nullptr;
            w.mask->getActors(a,b);
            const PxU32 first=(mode>>2)&1;
            if(a!=w.actors[first] || b!=w.actors[1-first]) return false;
            // With one triangle on each surface, suppressing the entire
            // shape pair is an independent CUDA control for the API contract.
            suppressed.seekg(8ull*count*duoFrames*(mode|32u));
        }
        if(linked)
        {
            w.link=stitch(sdk,*w.actors[0],*w.actors[1],mode,grid);
            if(!w.link) return false;
            PxActor *a=nullptr,*b=nullptr;
            w.link->getActors(a,b);
            if(a!=w.actors[(mode>>6)&1] || b!=w.actors[1-((mode>>6)&1)]) return false;
        }
        for(PxU32 f=0;f<duoFrames;++f)
        {
            if(f==8 && (mode&128)) PX_RELEASE(w.link);
            PxU32 error=0;
            if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&error) || error) return false;
            for(auto* actor:w.actors)
            {
                if(!PxDownloadVulkanSurfaceData(*actor,data,F::eALL)) return false;
                const auto b=actor->getWorldBounds(1.f);
                const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                                     actor->getWakeCounter(),actor->isSleeping()?1.f:0.f};
                float actual[308],reference[308];
                std::memcpy(actual,state,48*n);
                std::memcpy(actual+12*n,stats,sizeof(stats));
                if(!in.read(reinterpret_cast<char*>(reference),4*count)) return false;
                if(masked)
                {
                    float control[44];
                    if(!suppressed.read(reinterpret_cast<char*>(control),sizeof(control))) return false;
                    for(PxU32 j=0;j<count;++j)
                        if(!std::isfinite(control[j]) || !std::isfinite(actual[j]) || actual[j]!=control[j])
                        {
                            std::printf("Masked duo control mode %u frame %u field %u %.9g vs %.9g\n",mode,f,j,actual[j],control[j]);
                            return false;
                        }
                }
                for(PxU32 j=0;j<count;++j)
                {
                    if(!std::isfinite(reference[j]) || !std::isfinite(actual[j])) return false;
                    const bool exact=(j<12*n && (j%4==3 || j>=8*n)) || j==count-1;
                    const float diff=PxAbs(actual[j]-reference[j]);
                    if(exact && diff!=0) return false;
                    if(diff>1e-5f)
                    {
                        if(!over) std::printf("first mismatch at mode %u frame %u field %u %.9g vs %.9g\n",
                                              mode,f,j,actual[j],reference[j]);
                        ++over;
                    }
                    peak=PxMax(peak,diff);
                    ++checked;
                }
            }
        }
        if((mode&15)==0)
        {
            w.scene->removeActor(*w.actors[0]);
            if(w.scene->getNbDeformableSurfaces()!=1 || w.actors[0]->getScene() ||
               !w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true) ||
               !w.scene->addActor(*w.actors[0]) || !w.scene->simulate(1.f/64.f) ||
               !w.scene->fetchResults(true)) return false;
            PX_RELEASE(w.scene);
            for(auto* actor:w.actors)
                if(actor->getScene() || !PxDownloadVulkanSurfaceData(*actor,data,F::eALL)) return false;
        }
    }
    if(masked)
    {
        std::printf("Surface maskduo full: %u/%u above 1e-5, max %.9g, parity %s\n",over,checked,peak,over?"FAILED":"passed");
        differences+=over;
        return checked==180224 && in.peek()==std::char_traits<char>::eof();
    }
    if(linked)
    {
        std::printf("Surface %s full: %u/%u above 1e-5, max %.9g, parity %s\n",grid?"patch":"stitch",
                    over,checked,peak,over?"FAILED":"passed");
        differences+=over;
        return checked==(grid?2523136u:360448u) && in.peek()==std::char_traits<char>::eof();
    }
    std::printf("Surface duo %u: %u/%u above 1e-5, max %.9g\n",PxU32(adjacent),over,checked,peak);
    return checked==180224 && in.peek()==std::char_traits<char>::eof() && !over;
}

// A touches B. C starts at the exact position of B, with A-C excluded by
// element filter and B-C suppressed by shape filter. Check all three against
// a stock three-body scene with both exclusions via its shape filter.
static bool surfaceFilterScope(PxPhysics& sdk,PxVulkanContext& context,const std::string& path)
{
    struct Dispatcher3 : PxCpuDispatcher
    {
        void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
        PxU32 getWorkerCount() const override { return 0; }
    } cpu;
    using F=PxDeformableSurfaceDataFlag;
    const auto file=path.substr(0,path.find_last_of("/\\")+1)+"surface-masktrio-v1.ref";
    std::ifstream control(file,std::ios::binary);
    if(!control) return false;
    PxU32 checked=0;
    for(PxU32 mode=0;mode<duoModes;++mode)
    {
        if(mode&32) continue;
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.cpuDispatcher=&cpu;
        setupDuoScene(desc,mode);
        desc.filterShader=[](PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                             PxPairFlags& flags,const void*,PxU32)->PxFilterFlags
        {
            flags=PxPairFlag::eCONTACT_DEFAULT;
            return a.word1 && b.word1?PxFilterFlag::eSUPPRESS:PxFilterFlag::eDEFAULT;
        };
        struct Trio
        {
            PxScene* scene;
            PxDeformableSurface* actors[3];
            PxDeformableElementFilter* filter=nullptr;
            ~Trio() { PX_RELEASE(filter); for(auto*& actor:actors) PX_RELEASE(actor); PX_RELEASE(scene); }
        } w{PxCreateVulkanScene(sdk,desc,context),{}};
        if(!w.scene) return false;
        PxVec4 state[9];
        PxVulkanSurfaceHostData data={state,state+3,state+6,3};
        for(PxU32 j=0;j<3;++j)
        {
            const PxU32 id=j==2?2:j^((mode>>6)&1u);
            auto* actor=w.actors[id]=PxCreateVulkanDeformableSurface(sdk,context);
            if(!actor || !setupDuo(sdk,*actor,*w.scene,mode|32,state,PxU32(id!=0),true) ||
               !PxUploadVulkanSurfaceData(*actor,data,F::eALL)) return false;
        }
        PxDeformableSurface* ends[]={w.actors[0],w.actors[2]};
        w.filter=maskDuo(sdk,ends,mode);
        if(!w.filter) return false;
        for(PxU32 f=0;f<duoFrames;++f)
        {
            PxU32 error=0;
            if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&error) || error) return false;
            float expected[3][44];
            if(!control.read(reinterpret_cast<char*>(expected),sizeof(expected))) return false;
            for(PxU32 id=0;id<3;++id)
            {
                auto& actor=*w.actors[id];
                if(!PxDownloadVulkanSurfaceData(actor,data,F::eALL)) return false;
                const auto b=actor.getWorldBounds(1.f);
                const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                                     actor.getWakeCounter(),actor.isSleeping()?1.f:0.f};
                float actual[44];
                std::memcpy(actual,state,sizeof(state));
                std::memcpy(actual+36,stats,sizeof(stats));
                for(PxU32 k=0;k<44;++k)
                {
                    if(!std::isfinite(actual[k]) || !std::isfinite(expected[id][k]) || actual[k]!=expected[id][k])
                    {
                        std::printf("Surface trio mode %u frame %u actor %u field %u %.9g vs %.9g\n",mode,f,id,k,actual[k],expected[id][k]);
                        return false;
                    }
                    ++checked;
                }
            }
        }
        PX_RELEASE(w.actors[2]);
        PxActor *a=nullptr,*b=nullptr;
        w.filter->getActors(a,b);
        if((mode&4?b:a)!=w.actors[0] || (mode&4?a:b)) return false;
    }
    std::printf("Surface filter scope: %u three-actor values exact\n",checked);
    return checked==135168 && control.peek()==std::char_traits<char>::eof();
}
