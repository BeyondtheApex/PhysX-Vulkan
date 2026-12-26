// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfacePinCases.h"
#include <fstream>
#include <cmath>
// Excerpt of SurfacePinRegression.h for the single-surface capture.
static bool surfacePinScenes(std::ostream& trace,PxPhysics& sdk,PxVulkanContext& context,const std::string& path,PxU32 kind,PxU32& differences)
{
    using F=PxDeformableSurfaceDataFlag;
    const char* names[]={"surface-world-v1.ref","surface-static-v1.ref","surface-offset-v1.ref",
                         "surface-floor-v1.ref","surface-corner-v1.ref","surface-corner-repeat-v1.ref",
                         "surface-ball-v1.ref","surface-net-v1.ref","surface-net-repeat-v1.ref",
                         "surface-far-v1.ref","surface-capsule-v1.ref",
                         "surface-maskplane-v1.ref","surface-maskball-v1.ref","surface-maskcapsule-v1.ref","surface-masknet-v1.ref",
                         "surface-box-v1.ref","surface-tilt-v1.ref","surface-boxnet-v1.ref","surface-maskbox-v1.ref","surface-maskboxnet-v1.ref",
                         "surface-boxnet-repeat-v1.ref","surface-maskboxnet-repeat-v1.ref",
                         "surface-hull-v1.ref","surface-prism-v1.ref","surface-cap-v1.ref","surface-hullnet-v1.ref","surface-maskprism-v1.ref","surface-maskhullnet-v1.ref","surface-hullnet-repeat-v1.ref","surface-maskhullnet-repeat-v1.ref","surface-cap-repeat-v1.ref",
                         "surface-ground-v1.ref","surface-tiles-v1.ref","surface-tilesnet-v1.ref","surface-height-v1.ref","surface-heightnet-v1.ref","surface-masktiles-v1.ref","surface-maskheight-v1.ref","surface-masktilesnet-v1.ref","surface-maskheightnet-v1.ref","surface-tilesnet-repeat-v1.ref","surface-heightnet-repeat-v1.ref",
                         "surface-fieldsurface-v1.ref","surface-fieldnet-v1.ref","surface-maskfieldsurface-v1.ref","surface-maskfieldnet-v1.ref","surface-fieldnet-repeat-v1.ref","surface-maskfieldnet-repeat-v1.ref",
                         "surface-groundmirror-v1.ref"};
    const char* labels[]={"worldpin","staticpin","offsetpin","floor","corner","cornerrepeat",
                          "ball","net","netrepeat","far","capsule","maskplane","maskball","maskcapsule","masknet",
                          "box","tilt","boxnet","maskbox","maskboxnet","boxnetrepeat","maskboxnetrepeat",
                          "hull","prism","cap","hullnet","maskprism","maskhullnet","hullnetrepeat","maskhullnetrepeat","caprepeat",
                          "ground","tiles","tilesnet","height","heightnet","masktiles","maskheight","masktilesnet","maskheightnet","tilesnetrepeat","heightnetrepeat",
                          "fieldsurface","fieldnet","maskfieldsurface","maskfieldnet","fieldnetrepeat","maskfieldnetrepeat","groundmirror"};
    const PxU32 capture=kind;
    if(capture==28) kind=25;
    if(capture==29) kind=27;
    if(capture==30) kind=24;
    const bool filtering=(kind>=11 && kind<=14) || kind==18 || kind==19 || kind==21 || (kind>=26 && kind<=27) || (kind>=36 && kind<=39) || kind==44 || kind==45 || kind==47;
    kind=surfaceScenario(kind);
    if(kind==5 || kind==8) --kind;
    const auto folder=path.substr(0,path.find_last_of("/\\")+1);
    std::ifstream in(folder+names[capture],std::ios::binary);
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
        setupPinnedSurfaceScene(desc,mode,kind);
        struct World
        {
            PxScene* scene;
            PxDeformableSurface* actor;
            PxDeformableAttachment* link=nullptr;
            PxRigidStatic* rigid=nullptr;
            PxRigidStatic* auxiliary=nullptr;
            PxDeformableElementFilter *mask=nullptr,*extra=nullptr;
            ~World() { PX_RELEASE(auxiliary); PX_RELEASE(extra); PX_RELEASE(mask); PX_RELEASE(link); PX_RELEASE(actor); PX_RELEASE(rigid); PX_RELEASE(scene); }
        } w{PxCreateVulkanScene(sdk,desc,context),PxCreateVulkanDeformableSurface(sdk,context)};
        PxVec4 state[75];
        const PxU32 n=usesSurfaceGrid(kind)?25u:3u;
        PxVulkanSurfaceHostData data={state,state+n,state+2*n,n};
        PxDeformableSurface* found=nullptr;
        VkDescriptorBufferInfo before={},after={};
        if(!w.scene || !w.actor || !setupPinnedSurface(sdk,*w.actor,*w.scene,mode,state,kind) ||
           w.actor->getScene()!=w.scene || w.scene->getNbDeformableSurfaces()!=1 ||
           w.scene->getDeformableSurfaces(&found,1)!=1 || found!=w.actor ||
           !PxUploadVulkanSurfaceData(*w.actor,data,F::eALL) ||
           !PxGetVulkanSurfaceBuffer(*w.actor,F::ePOSITION_INVMASS,before)) return false;
        const bool obstacle=kind>=3;
        if(obstacle)
        {
            w.rigid=capture==48?addSurfaceTerrain(sdk,*w.scene,mode,kind,false,true):
                                addSurfaceObstacle(sdk,*w.scene,mode,kind);
            if(!w.rigid) return false;
        }
        else if(kind)
        {
            w.rigid=sdk.createRigidStatic(kind==2?pinStaticPose(false):PxTransform(PxIdentity));
            if(!w.rigid || !w.scene->addActor(*w.rigid)) return false;
        }
        auto filterEndpoints=[&](){
            PxActor *a=nullptr,*b=nullptr;
            w.mask->getActors(a,b);
            return ((mode&2)?b:a)==w.actor && ((mode&2)?a:b)==w.rigid;
        };
        if(filtering)
        {
            w.mask=filterSurface(sdk,*w.actor,*w.rigid,mode,usesSurfaceGrid(kind),false);
            if(!w.mask || !filterEndpoints()) return false;
            if(mode&64)
            {
                w.extra=filterSurface(sdk,*w.actor,*w.rigid,mode,usesSurfaceGrid(kind),true);
                if(!w.extra) return false;
            }
        }
        else if(!obstacle || (mode&64))
        {
            w.link=anchorSurface(sdk,*w.actor,mode,obstacle?nullptr:w.rigid);
            if(!w.link) return false;
        }
        auto endpoints=[&](){
            PxActor *a=nullptr,*b=nullptr;
            w.link->getActors(a,b);
            return ((mode&8)?b:a)==w.actor && ((mode&8)?a:b)==(obstacle?nullptr:w.rigid);
        };
        if(w.link && !endpoints()) return false;
        const PxU32 count=n*12+8;
        for(PxU32 f=0;f<pinFrames;++f)
        {
            // Force a face table to appear without growing the contact buffer.
            // Both extra planes are masked. The replacement sphere is far away.
            if(filtering && kind==3 && f<2)
            {
                PX_RELEASE(w.auxiliary);
                w.auxiliary=addSurfaceObstacle(sdk,*w.scene,mode,f?9:4);
                if(!w.auxiliary) return false;
            }
            if(filtering && f==4 && (mode&8)) PX_RELEASE(w.mask);
            if(filtering && f==11) PX_RELEASE(w.extra);
            if(usesSurfaceGrid(kind) && (mode&32))
            {
                if(f==5) w.scene->removeActor(*w.rigid);
                if(f==9 && !w.scene->addActor(*w.rigid)) return false;
            }
            if(kind==2 && f==2) w.rigid->setGlobalPose(pinStaticPose(true));
            if(!obstacle && f==4 && (mode&32)) w.link->updatePose(PxTransform(PxVec3(0,.00390625f,0)));
            if(!obstacle && f==8 && (mode&64)) PX_RELEASE(w.link);
            PxU32 error=0;
            if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&error) || error ||
               !PxDownloadVulkanSurfaceData(*w.actor,data,F::eALL)) return false;
            auto b=w.actor->getWorldBounds(1.f);
            const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                                 w.actor->getWakeCounter(),w.actor->isSleeping()?1.f:0.f};
            float actual[308],reference[308],control[308];
            std::memcpy(actual,state,n*48);
            std::memcpy(actual+n*12,stats,sizeof(stats));
            if(!trace.write(reinterpret_cast<const char*>(actual),count*4)) return false;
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
        if(w.mask)
        {
            w.scene->removeActor(*w.rigid);
            if(!filterEndpoints() || !w.scene->addActor(*w.rigid)) return false;
            if(mode&4) { PX_RELEASE(w.actor); }
            else { PX_RELEASE(w.rigid); }
            if(!filterEndpoints()) return false;
            PX_RELEASE(w.rigid);
            PX_RELEASE(w.actor);
            if(!filterEndpoints()) return false;
        }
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
    std::printf("Surface %s full: %u/%u above 1e-5, max %.9g, parity %s\n",labels[capture],over,checked,peak,
                over?"FAILED":"passed");
    std::fflush(stdout);
    differences+=over;
    return checked==(usesSurfaceGrid(kind)?630784u:90112u) && in.peek()==std::char_traits<char>::eof() &&
           (kind || identity.peek()==std::char_traits<char>::eof());
}
