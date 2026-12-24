// SPDX-License-Identifier: Apache-2.0
#include "SurfacePairCases.h"
#include <fstream>
#include <cmath>
static bool surfacePairScenes(PxPhysics& sdk,PxVulkanContext& context,const std::string& path,bool adjacent)
{
    using F=PxDeformableSurfaceDataFlag;
    struct PairDispatcher : PxCpuDispatcher
    {
        void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
        PxU32 getWorkerCount() const override { return 0; }
    } dispatcher;
    const char* name=adjacent?"surface-pair-near-v1.ref":"surface-pair-v1.ref";
    std::ifstream in(path.substr(0,path.find_last_of("/\\")+1)+name,std::ios::binary);
    if(!in) return false;
    PxU32 checked=0,over=0;
    float peak=0;
    for(PxU32 mode=0;mode<duoModes;++mode)
    {
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.cpuDispatcher=&dispatcher;
        desc.filterShader=PxDefaultSimulationFilterShader;
        setupDuoScene(desc,mode);
        struct World
        {
            PxScene* scene;
            PxDeformableSurface* actors[2];
            ~World() { for(auto*& actor:actors) PX_RELEASE(actor); PX_RELEASE(scene); }
        } w{PxCreateVulkanScene(sdk,desc,context),{}};
        if(!w.scene) return false;
        PxVec4 state[9];
        PxVulkanSurfaceHostData data={state,state+3,state+6,3};
        for(PxU32 step=0;step<2;++step)
        {
            const PxU32 id=step^((mode>>6)&1u);
            auto* actor=w.actors[id]=PxCreateVulkanDeformableSurface(sdk,context);
            if(!actor || !setupDuo(sdk,*actor,*w.scene,mode,state,id,adjacent) ||
               !PxUploadVulkanSurfaceData(*actor,data,F::eALL)) return false;
        }
        if(w.scene->getNbDeformableSurfaces()!=2) return false;
        for(PxU32 f=0;f<duoFrames;++f)
        {
            PxU32 error=0;
            if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&error) || error) return false;
            for(auto* actor:w.actors)
            {
                if(!PxDownloadVulkanSurfaceData(*actor,data,F::eALL)) return false;
                const auto b=actor->getWorldBounds(1.f);
                const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                                     actor->getWakeCounter(),actor->isSleeping()?1.f:0.f};
                float actual[44],reference[44];
                std::memcpy(actual,state,sizeof(state));
                std::memcpy(actual+36,stats,sizeof(stats));
                if(!in.read(reinterpret_cast<char*>(reference),sizeof(reference))) return false;
                for(PxU32 j=0;j<44;++j)
                {
                    if(!std::isfinite(reference[j]) || !std::isfinite(actual[j])) return false;
                    const bool exact=(j<36 && (j%4==3 || j>=24)) || j==43;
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
    std::printf("Surface duo %u: %u/%u above 1e-5, max %.9g\n",PxU32(adjacent),over,checked,peak);
    return checked==180224 && in.peek()==std::char_traits<char>::eof() && !over;
}
