// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceCases.h"
#include <fstream>
#include <cmath>
static bool surfaceScenes(PxPhysics& sdk,PxVulkanContext& context,const std::string& path)
{
    using F=PxDeformableSurfaceDataFlag;
    std::ifstream in(path.substr(0,path.find_last_of("/\\")+1)+"surface-scene-v1.ref",std::ios::binary);
    if(!in) return false;
    PxU32 frames=0,checked=0,over=0;
    float peak=0;
    struct SurfaceDispatcher : PxCpuDispatcher
    {
        void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
        PxU32 getWorkerCount() const override { return 0; }
    } dispatcher;
    for(PxU32 mode=0;mode<surfaceModes;++mode)
    {
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.cpuDispatcher=&dispatcher;
        desc.filterShader=PxDefaultSimulationFilterShader;
        setupSurfaceScene(desc,mode);
        struct World
        {
            PxScene* scene;
            PxDeformableSurface* actor;
            ~World() { PX_RELEASE(actor); PX_RELEASE(scene); }
        } w{PxCreateVulkanScene(sdk,desc,context),PxCreateVulkanDeformableSurface(sdk,context)};
        PxVec4 state[3*largestSurface];
        const PxU32 n=surfaceCount(mode);
        PxVulkanSurfaceHostData data={state,state+n,state+2*n,n};
        PxDeformableSurface* found=nullptr;
        VkDescriptorBufferInfo before={},after={};
        if(!w.scene || !w.actor || !setupSurface(sdk,*w.actor,*w.scene,mode,state) ||
           w.actor->getScene()!=w.scene || w.scene->getNbDeformableSurfaces()!=1 ||
           w.scene->getDeformableSurfaces(&found,1)!=1 || found!=w.actor ||
           !PxUploadVulkanSurfaceData(*w.actor,data,F::eALL) ||
           !PxGetVulkanSurfaceBuffer(*w.actor,F::ePOSITION_INVMASS,before)) return false;
        const PxU32 count=n*12+8;
        for(PxU32 f=0;f<surfaceFrames(mode);++f)
        {
            ++frames;
            surfaceWake(*w.actor,mode,f);
            PxU32 error=0;
            if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&error) || error ||
               !PxDownloadVulkanSurfaceData(*w.actor,data,F::eALL)) return false;
            auto b=w.actor->getWorldBounds(1.f);
            const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                                 w.actor->getWakeCounter(),w.actor->isSleeping()?1.f:0.f};
            float actual[12*largestSurface+8],reference[12*largestSurface+8];
            std::memcpy(actual,state,n*48);
            std::memcpy(actual+n*12,stats,sizeof(stats));
            if(!in.read(reinterpret_cast<char*>(reference),count*4)) return false;
            for(PxU32 j=0;j<count;++j)
            {
                if(!std::isfinite(reference[j]) || !std::isfinite(actual[j])) return false;
                const bool exact=(j<n*12 && (j%4==3 || j>=n*8)) || j==count-1;
                const float diff=PxAbs(actual[j]-reference[j]);
                if(diff>(exact?0.f:1e-5f))
                {
                    if(!over) std::printf("Surface scene mismatch mode %u frame %u field %u: %.9g vs %.9g\n",
                                          mode,f,j,actual[j],reference[j]);
                    ++over;
                }
                peak=PxMax(peak,diff);
                ++checked;
            }
        }
        if(!PxGetVulkanSurfaceBuffer(*w.actor,F::ePOSITION_INVMASS,after) || before.buffer!=after.buffer) return false;
        if(mode&1)
        {
            w.scene->removeActor(*w.actor);
            if(w.scene->getNbDeformableSurfaces() || w.actor->getScene() || !w.scene->addActor(*w.actor)) return false;
            PX_RELEASE(w.scene);
            if(w.actor->getScene() || !PxDownloadVulkanSurfaceData(*w.actor,data,F::eALL)) return false;
        }
    }
    std::printf("Public surface scenes: %u frames, %u values, %u over tolerance, max %.9g\n",
                frames,checked,over,peak);
    return frames==2304 && checked==1009152 && !over && in.peek()==std::char_traits<char>::eof();
}
