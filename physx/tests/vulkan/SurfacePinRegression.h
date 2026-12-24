// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfacePinCases.h"
#include <fstream>
#include <cmath>
static bool surfacePinScenes(PxPhysics& sdk,PxVulkanContext& context,const std::string& path,PxU32 kind,PxU32& differences)
{
    using F=PxDeformableSurfaceDataFlag;
    const char* names[]={"surface-world-v1.ref","surface-static-v1.ref","surface-offset-v1.ref"};
    const char* labels[]={"worldpin","staticpin","offsetpin"};
    const auto folder=path.substr(0,path.find_last_of("/\\")+1);
    std::ifstream in(folder+names[kind],std::ios::binary);
    // Stock world triangles ignore pose changes and release. Also require the
    // behavior of the same attachment on an identity static body.
    std::ifstream identity;
    if(!kind) identity.open(folder+names[1],std::ios::binary);
    if(!in || (!kind && !identity)) return false;
    PxU32 checked=0,over=0;
    float peak=0;
    struct SurfaceDispatcher : PxCpuDispatcher
    {
        void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
        PxU32 getWorkerCount() const override { return 0; }
    } dispatcher;
    for(PxU32 mode=0;mode<pinModes;++mode)
    {
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.cpuDispatcher=&dispatcher;
        desc.filterShader=PxDefaultSimulationFilterShader;
        setupPinnedSurfaceScene(desc,mode);
        struct World
        {
            PxScene* scene;
            PxDeformableSurface* actor;
            PxDeformableAttachment* link=nullptr;
            PxRigidStatic* rigid=nullptr;
            ~World() { PX_RELEASE(link); PX_RELEASE(actor); PX_RELEASE(rigid); PX_RELEASE(scene); }
        } w{PxCreateVulkanScene(sdk,desc,context),PxCreateVulkanDeformableSurface(sdk,context)};
        PxVec4 state[9];
        const PxU32 n=3;
        PxVulkanSurfaceHostData data={state,state+n,state+2*n,n};
        PxDeformableSurface* found=nullptr;
        VkDescriptorBufferInfo before={},after={};
        if(!w.scene || !w.actor || !setupPinnedSurface(sdk,*w.actor,*w.scene,mode,state) ||
           w.actor->getScene()!=w.scene || w.scene->getNbDeformableSurfaces()!=1 ||
           w.scene->getDeformableSurfaces(&found,1)!=1 || found!=w.actor ||
           !PxUploadVulkanSurfaceData(*w.actor,data,F::eALL) ||
           !PxGetVulkanSurfaceBuffer(*w.actor,F::ePOSITION_INVMASS,before)) return false;
        if(kind)
        {
            w.rigid=sdk.createRigidStatic(kind==2?pinStaticPose(false):PxTransform(PxIdentity));
            if(!w.rigid || !w.scene->addActor(*w.rigid)) return false;
        }
        w.link=anchorSurface(sdk,*w.actor,mode,w.rigid);
        if(!w.link) return false;
        auto endpoints=[&](){
            PxActor *a=nullptr,*b=nullptr;
            w.link->getActors(a,b);
            return ((mode&8)?b:a)==w.actor && ((mode&8)?a:b)==w.rigid;
        };
        if(!endpoints()) return false;
        const PxU32 count=n*12+8;
        for(PxU32 f=0;f<pinFrames;++f)
        {
            if(kind==2 && f==2) w.rigid->setGlobalPose(pinStaticPose(true));
            if(f==4 && (mode&32)) w.link->updatePose(PxTransform(PxVec3(0,.00390625f,0)));
            if(f==8 && (mode&64)) PX_RELEASE(w.link);
            PxU32 error=0;
            if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&error) || error ||
               !PxDownloadVulkanSurfaceData(*w.actor,data,F::eALL)) return false;
            auto b=w.actor->getWorldBounds(1.f);
            const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                                 w.actor->getWakeCounter(),w.actor->isSleeping()?1.f:0.f};
            float actual[44],reference[44],control[44];
            std::memcpy(actual,state,n*48);
            std::memcpy(actual+n*12,stats,sizeof(stats));
            if(!kind && !identity.read(reinterpret_cast<char*>(control),count*4)) return false;
            if(!in.read(reinterpret_cast<char*>(reference),count*4)) return false;
            for(PxU32 j=0;j<count;++j)
            {
                if(!std::isfinite(reference[j]) || !std::isfinite(actual[j])) return false;
                const bool exact=(j<n*12 && (j%4==3 || j>=n*8)) || j==count-1;
                const float diff=PxAbs(actual[j]-reference[j]);
                if(exact && diff!=0) return false;
                if(!kind && (!std::isfinite(control[j]) || PxAbs(actual[j]-control[j])>(exact?0.f:1e-5f))) return false;
                if(diff>1e-5f)
                {
                    if(!over) std::printf("Surface pin mismatch mode %u frame %u field %u: %.9g vs %.9g\n",
                                          mode,f,j,actual[j],reference[j]);
                    ++over;
                }
                peak=PxMax(peak,diff);
                ++checked;
            }
        }
        if(!PxGetVulkanSurfaceBuffer(*w.actor,F::ePOSITION_INVMASS,after) || before.buffer!=after.buffer) return false;
        if(w.link && !(mode&16))
        {
            auto step=[&](){ return w.scene->simulate(1.f/64.f) && w.scene->fetchResults(true); };
            if(w.rigid)
            {
                w.scene->removeActor(*w.rigid);
                if(w.rigid->getScene() || !step() || !w.scene->addActor(*w.rigid) || !step()) return false;
            }
            w.scene->removeActor(*w.actor);
            if(w.scene->getNbDeformableSurfaces() || w.actor->getScene() || !w.scene->addActor(*w.actor) ||
               !step() || !endpoints()) return false;
            if(mode&1)
            {
                PX_RELEASE(w.scene);
                if(w.actor->getScene() || !PxDownloadVulkanSurfaceData(*w.actor,data,F::eALL)) return false;
            }
            if(mode&2)
            {
                PX_RELEASE(w.rigid);
                if(!endpoints() || (w.scene && !step())) return false;
            }
            PX_RELEASE(w.actor);
            if(!endpoints()) return false;
            PX_RELEASE(w.rigid);
            if(!endpoints()) return false;
        }
    }
    std::printf("Surface %s full: %u/%u above 1e-5, max %.9g, parity %s\n",labels[kind],over,checked,peak,
                over?"FAILED":"passed");
    differences+=over;
    return checked==90112 && in.peek()==std::char_traits<char>::eof() &&
           (kind || identity.peek()==std::char_traits<char>::eof());
}
