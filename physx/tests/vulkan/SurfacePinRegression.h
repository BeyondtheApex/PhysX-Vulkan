// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfacePinCases.h"
#include <fstream>
#include <cmath>
static bool surfacePinScenes(PxPhysics& sdk,PxVulkanContext& context,const std::string& path,PxU32 kind,PxU32& differences)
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

static bool surfaceRigidRollback(PxPhysics& sdk,PxVulkanContext& context,Errors& errors,PxU32 kind)
{
    const bool finiteShape=kind!=3;
    const PxU32 slots=kind==34?17u:(kind==24?5u:4u);
    using F=PxDeformableSurfaceDataFlag;
    struct Host : PxCpuDispatcher
    {
        void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
        PxU32 getWorkerCount() const override { return 0; }
    } dispatcher;
    for(PxU32 mode=0;mode<16;++mode)
    {
        const PxU32 actorMode=(kind==34 || kind==32)?(mode&3u):mode;
        PxVec4 control[18];
        for(PxU32 trial=0;trial<(finiteShape?3u:2u);++trial)
        {
            PxSceneDesc desc(sdk.getTolerancesScale());
            desc.cpuDispatcher=&dispatcher;
            desc.filterShader=PxDefaultSimulationFilterShader;
            setupPinnedSurfaceScene(desc,mode,kind);
            desc.gpuDynamicsConfig.maxDeformableSurfaceContacts=finiteShape?(trial==2?slots:slots-1):1;
            struct World
            {
                PxScene* scene;
                PxDeformableSurface* actor;
                PxRigidStatic* rigid=nullptr;
                PxDeformableSurface* sibling=nullptr;
                ~World() { PX_RELEASE(sibling); PX_RELEASE(rigid); PX_RELEASE(actor); PX_RELEASE(scene); }
            } w{PxCreateVulkanScene(sdk,desc,context),PxCreateVulkanDeformableSurface(sdk,context)};
            PxVec4 state[18];
            for(PxVec4& x:state) x=PxVec4(0.f);
            PxVulkanSurfaceHostData other={state+9,state+12,state+15,3};
            PxVulkanSurfaceHostData data={state,state+3,state+6,3};
            if(!w.scene || !w.actor || !setupPinnedSurface(sdk,*w.actor,*w.scene,actorMode,state,kind) ||
               !PxUploadVulkanSurfaceData(*w.actor,data,F::eALL)) return false;
            if(mode&8)
            {
                w.sibling=PxCreateVulkanDeformableSurface(sdk,context);
                if(!w.sibling || !setupPinnedSurface(sdk,*w.sibling,*w.scene,actorMode,state+9,kind)) return false;
                for(PxU32 i=9;i<12;++i) state[i].x+=4.f;
                if(!PxUploadVulkanSurfaceData(*w.sibling,other,F::eALL)) return false;
            }
            // Freeze the terrain transform and the tessellation for capacity checks.
            const PxU32 obstacleMode=kind==34?0u:(finiteShape?mode&~6u:mode);
            w.rigid=kind==32?addSurfaceTerrain(sdk,*w.scene,0,kind,true):
                             addSurfaceObstacle(sdk,*w.scene,obstacleMode,kind);
            if(!w.rigid) return false;
            const PxTransform away(PxVec3(-2.f,0,0)),nearby=w.rigid->getGlobalPose();
            auto step=[&](PxU32 expected){
                PxU32 error=0;
                if(!w.scene->simulate(1.f/64.f)) return false;
                if(mode&4)
                {
                    const PxContactPairHeader* pairs=nullptr;
                    PxU32 count=0;
                    if(!w.scene->fetchResultsStart(pairs,count,true) || count) return false;
                    w.scene->fetchResultsFinish(&error);
                }
                else if(!w.scene->fetchResults(true,&error)) return false;
                if(error!=expected ||
                   !PxDownloadVulkanSurfaceData(*w.actor,data,F::eALL) ||
                   (w.sibling && !PxDownloadVulkanSurfaceData(*w.sibling,other,F::eALL)))
                {
                    std::printf("Fault mode %u expected %u got %u\n",mode,expected,error);
                    return false;
                }
                return true;
            };
            auto enableObstacle=[&](bool enable) {
                if(kind!=34 || !(mode&2))
                {
                    w.rigid->setGlobalPose(enable?nearby:away);
                    return true;
                }
                // Keep the same field allocation and change its timestamp.
                // On failed simulation the next frame must not see stale samples.
                PxShape* shape=nullptr;
                if(w.rigid->getShapes(&shape,1)!=1) return false;
                const auto geo=static_cast<const PxHeightFieldGeometry&>(shape->getGeometry());
                PxHeightFieldSample samples[25]={};
                for(PxU32 i=0;i<25;++i)
                {
                    if(i&1) samples[i].setTessFlag();
                    if(!enable) samples[i].height=-128;
                }
                PxHeightFieldDesc field;
                field.nbRows=field.nbColumns=5;
                field.samples.data=samples;
                field.samples.stride=sizeof(*samples);
                const PxU32 stamp=geo.heightField->getTimestamp();
                if(!geo.heightField->modifySamples(0,0,field,true) || geo.heightField->getTimestamp()==stamp)
                    return false;
                shape->setGeometry(geo);
                return true;
            };
            if(!enableObstacle(false) || !step(0)) return false;
            if(trial==2)
            {
                if(!enableObstacle(true)) return false;
                if(!step(0) || std::memcmp(control,state,sizeof(state))==0) return false;
                continue;
            }
            if(trial)
            {
                PxVec4 before[18];
                std::memcpy(before,state,sizeof(state));
                if(!enableObstacle(true)) return false;
                errors.expected="Vulkan surface contact capacity exceeded.";
                errors.expectedCode=PxErrorCode::eINTERNAL_ERROR;
                if(!step(PxU32(PxErrorCode::eINTERNAL_ERROR)) || errors.expected || errors.failed ||
                   std::memcmp(before,state,sizeof(state))) return false;
                errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
                if(!enableObstacle(false)) return false;
            }
            if(!step(0)) return false;
            if(!trial) std::memcpy(control,state,sizeof(state));
            else if(std::memcmp(control,state,sizeof(state)))
            {
                std::printf("Retry mode %u failed %.9g vs %.9g\n",mode,state[0].x,control[0].x);
                return false;
            }
        }
    }
    std::puts(kind==34?"Surface height rollback: 16 exact fits, 16 overflows and retries verified":
              kind==32?"Surface tiles rollback: 16 exact fits, 16 overflows and retries verified":
              kind==24?"Surface cap rollback: 16 exact fits, 16 overflows and retries verified":
              kind==22?"Surface hull rollback: 16 exact fits, 16 overflows and retries verified":
              kind==15?"Surface box rollback: 16 exact fits, 16 overflows and retries verified":
                  "Surface plane rollback: 16 overflows, public buffers and retry verified");
    return true;
}

// Vulkan equivalence under signed PxMeshScale. Stock CUDA ground trajectories
// are checked separately by surfacePinScenes. Include all eight sign masks.
static bool surfaceGroundReflections(PxPhysics& sdk,PxVulkanContext& context)
{
    using F=PxDeformableSurfaceDataFlag;
    struct Host : PxCpuDispatcher
    {
        void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
        PxU32 getWorkerCount() const override { return 0; }
    } dispatcher;
    constexpr PxU32 ground=31;
    for(PxU32 mode=0;mode<pinModes;++mode)
    {
        float reference[pinFrames][44];
        for(PxU32 trial=0;trial<2;++trial)
        {
            PxSceneDesc desc(sdk.getTolerancesScale());
            desc.cpuDispatcher=&dispatcher;
            desc.filterShader=PxDefaultSimulationFilterShader;
            setupPinnedSurfaceScene(desc,mode,ground);
            struct World
            {
                PxScene* scene;
                PxDeformableSurface* actor;
                PxRigidStatic* rigid=nullptr;
                PxDeformableAttachment* link=nullptr;
                ~World() { PX_RELEASE(link); PX_RELEASE(actor); PX_RELEASE(rigid); PX_RELEASE(scene); }
            } w{PxCreateVulkanScene(sdk,desc,context),PxCreateVulkanDeformableSurface(sdk,context)};
            PxVec4 state[9];
            PxVulkanSurfaceHostData data={state,state+3,state+6,3};
            if(!w.scene || !w.actor || !setupPinnedSurface(sdk,*w.actor,*w.scene,mode,state,ground) ||
               !PxUploadVulkanSurfaceData(*w.actor,data,F::eALL)) return false;
            w.rigid=addSurfaceTerrain(sdk,*w.scene,mode,ground,false,trial!=0);
            if(!w.rigid) return false;
            if(mode&64)
            {
                w.link=anchorSurface(sdk,*w.actor,mode,nullptr);
                if(!w.link) return false;
            }
            for(PxU32 f=0;f<pinFrames;++f)
            {
                PxU32 error=0;
                if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&error) || error ||
                   !PxDownloadVulkanSurfaceData(*w.actor,data,F::eALL)) return false;
                const auto b=w.actor->getWorldBounds(1.f);
                if(!b.isValid() || b.isEmpty()) return false;
                const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                                     w.actor->getWakeCounter(),w.actor->isSleeping()?1.f:0.f};
                float actual[44];
                std::memcpy(actual,state,sizeof(state));
                std::memcpy(actual+36,stats,sizeof(stats));
                // Rest separation is 1/32. The ground is at -7/256.
                if(mode<4 && !f && PxAbs(actual[2]-.00390625f)>1e-5f) return false;
                for(PxU32 i=0;i<44;++i)
                {
                    if(!std::isfinite(actual[i])) return false;
                    if(!trial) reference[f][i]=actual[i];
                    else if(actual[i]!=reference[f][i])
                    {
                        std::printf("Surface ground reflection mode %u frame %u field %u: %.9g vs %.9g\n",
                                    mode,f,i,actual[i],reference[f][i]);
                        return false;
                    }
                }
            }
        }
    }
    std::printf("Surface ground reflections: %u values identical under eight sign masks\n",pinModes*pinFrames*44);
    return true;
}

// Each rigid has its own terrain query, even if the cooked mesh is shared.
// Count generated contacts using two public limits and verify recovery after
// removing one owner. A field generates 17, a layered mesh four and an SDF one.
static bool surfaceTerrainPairs(PxPhysics& sdk,PxVulkanContext& context,Errors& errors)
{
    using F=PxDeformableSurfaceDataFlag;
    struct Host : PxCpuDispatcher
    {
        void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
        PxU32 getWorkerCount() const override { return 0; }
    } dispatcher;
    struct Pair { PxU32 first,second,contacts; };
    const Pair pairs[]={{32,32,8},{32,0,8},{32,34,21},{34,32,21},{34,34,34},{32,42,5},{34,42,18}};
    for(PxU32 mode=0;mode<2;++mode)
    for(auto pair:pairs)
    for(PxU32 overflow=0;overflow<2;++overflow)
    {
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.cpuDispatcher=&dispatcher;
        desc.filterShader=PxDefaultSimulationFilterShader;
        setupPinnedSurfaceScene(desc,mode,32);
        desc.gpuDynamicsConfig.maxDeformableSurfaceContacts=pair.contacts-overflow;
        struct World
        {
            PxScene* scene;
            PxDeformableSurface* actor;
            PxRigidStatic *a=nullptr,*b=nullptr;
            ~World() { PX_RELEASE(a); PX_RELEASE(b); PX_RELEASE(actor); PX_RELEASE(scene); }
        } w{PxCreateVulkanScene(sdk,desc,context),PxCreateVulkanDeformableSurface(sdk,context)};
        PxVec4 state[9],initial[9];
        PxVulkanSurfaceHostData data={state,state+3,state+6,3};
        if(!w.scene || !w.actor || !setupPinnedSurface(sdk,*w.actor,*w.scene,mode,state,32) ||
           !PxUploadVulkanSurfaceData(*w.actor,data,F::eALL)) return false;
        std::memcpy(initial,state,sizeof(state));
        auto add=[&](PxU32 kind){
            if(kind==32) return addSurfaceTerrain(sdk,*w.scene,0,32,true);
            return addSurfaceObstacle(sdk,*w.scene,0,kind);
        };
        w.a=add(pair.first);
        if(!w.a) return false;
        if(pair.second) w.b=add(pair.second);
        else
        {
            PxShape* shape=nullptr;
            PxMaterial* material=nullptr;
            w.b=sdk.createRigidStatic(w.a->getGlobalPose());
            if(!w.b || w.a->getShapes(&shape,1)!=1 || shape->getMaterials(&material,1)!=1 ||
               !PxRigidActorExt::createExclusiveShape(*w.b,shape->getGeometry(),*material) ||
               !w.scene->addActor(*w.b)) return false;
        }
        if(!w.b) return false;
        auto step=[&](bool fault) {
            if(fault)
            {
                errors.expected="Vulkan surface contact capacity exceeded.";
                errors.expectedCode=PxErrorCode::eINTERNAL_ERROR;
            }
            PxU32 status=0;
            const bool ok=w.scene->simulate(1.f/64.f) && w.scene->fetchResults(true,&status) &&
                          status==(fault?PxU32(PxErrorCode::eINTERNAL_ERROR):0u) &&
                          !errors.failed && !errors.expected && PxDownloadVulkanSurfaceData(*w.actor,data,F::eALL);
            errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
            if(!ok) std::printf("Surface pair %u %u mode %u limit %u status %u\n",pair.first,pair.second,mode,
                                pair.contacts-overflow,status);
            return ok;
        };
        if(!step(overflow!=0)) return false;
        if(overflow)
        {
            if(std::memcmp(state,initial,sizeof(state))) return false;
            PX_RELEASE(w.a);
            if(!step(false)) return false;
        }
        for(auto& x:state) if(!x.isFinite()) return false;
        if(std::memcmp(state,initial,sizeof(state))==0) return false;
    }
    std::puts("Surface terrain pairs: 14 exact fits, 14 overflows and retries verified");
    return true;
}

// Two disjoint cloths each use two rigid contacts. A limit of three can
// only fail if the Vulkan scene combines their independent row streams.
static bool surfaceSharedRigidCapacity(PxPhysics& sdk,PxVulkanContext& ctx,Errors& errors)
{
    using F=PxDeformableSurfaceDataFlag;
    struct Host : PxCpuDispatcher
    {
        void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
        PxU32 getWorkerCount() const override { return 0; }
    } host;
    for(bool moving:{false,true})
    for(PxU32 mode=0;mode<2;++mode)
    for(PxU32 limit=3;limit<=4;++limit)
    {
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.cpuDispatcher=&host;
        desc.filterShader=PxDefaultSimulationFilterShader;
        setupPinnedSurfaceScene(desc,mode,moving?10:3);
        desc.gpuDynamicsConfig.maxDeformableSurfaceContacts=moving?limit-2:limit;
        struct World
        {
            PxScene* scene;
            PxDeformableSurface* cloth[2]={};
            PxRigidStatic* plane=nullptr;
            PxRigidDynamic* driver=nullptr;
            ~World() { PX_RELEASE(driver); PX_RELEASE(plane); PX_RELEASE(cloth[0]); PX_RELEASE(cloth[1]); PX_RELEASE(scene); }
        } w{PxCreateVulkanScene(sdk,desc,ctx)};
        if(!w.scene) return false;
        PxVec4 state[2][9],saved[2][9];
        auto data=[&](PxU32 i){ return PxVulkanSurfaceHostData{state[i],state[i]+3,state[i]+6,3}; };
        for(PxU32 i=0;i<2;++i)
        {
            w.cloth[i]=PxCreateVulkanDeformableSurface(sdk,ctx);
            if(!w.cloth[i] || !setupPinnedSurface(sdk,*w.cloth[i],*w.scene,mode,state[i],moving?10:3)) return false;
            for(PxU32 j=0;j<3;++j)
                if(moving) state[i][j].x+=1.25f*i;
                else state[i][j].y+=4.f*i;
            if(!PxUploadVulkanSurfaceData(*w.cloth[i],data(i),F::eALL)) return false;
        }
        std::memcpy(saved,state,sizeof(state));
        const PxTransform initial(PxVec3(1.125f,.25f,-.27734375f));
        if(moving)
        {
            auto* mat=sdk.createMaterial(.375f,.25f,0);
            w.driver=sdk.createRigidDynamic(initial);
            auto* shape=mat && w.driver?
                PxRigidActorExt::createExclusiveShape(*w.driver,PxCapsuleGeometry(.25f,1.25f),*mat):nullptr;
            PX_RELEASE(mat);
            if(!shape || !w.scene->addActor(*w.driver)) return false;
        }
        else
        {
            w.plane=addSurfacePlanes(sdk,*w.scene,mode,false);
            if(!w.plane) return false;
        }
        auto step=[&](bool fault){
            const float wakeBefore=moving?w.driver->getWakeCounter():0.f;
            if(fault)
            {
                errors.expected="Vulkan surface contact capacity exceeded.";
                errors.expectedCode=PxErrorCode::eINTERNAL_ERROR;
            }
            PxU32 status=0;
            const bool ok=w.scene->simulate(1.f/64.f) && w.scene->fetchResults(true,&status);
            errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
            if(!ok || errors.expected || errors.failed || status!=(fault?PxU32(PxErrorCode::eINTERNAL_ERROR):0u))
                return false;
            if(moving)
            {
                const auto x=w.driver->getGlobalPose();
                const auto v=w.driver->getLinearVelocity(),omega=w.driver->getAngularVelocity();
                if(!x.isValid() || !v.isFinite() || !omega.isFinite()) return false;
                if(fault && (!(x==initial) || !v.isZero() || !omega.isZero() ||
                             w.driver->getWakeCounter()!=wakeBefore || w.driver->isSleeping())) return false;
                if(!fault && !(v.z<-.015625f)) return false;
            }
            for(PxU32 i=0;i<2;++i) if(w.cloth[i])
            {
                auto view=data(i);
                if(!PxDownloadVulkanSurfaceData(*w.cloth[i],view,F::eALL)) return false;
                if(fault!=(std::memcmp(saved[i],state[i],sizeof(state[i]))==0)) return false;
                for(auto& v:state[i]) if(!v.isFinite()) return false;
            }
            return true;
        };
        if(!step(limit==3)) return false;
        if(limit==3)
        {
            PX_RELEASE(w.cloth[1]);
            if(!step(false)) return false;
        }
    }
    std::puts("Surface shared dynamic capsule: exact capacity, unpublished pose and retry passed");
    std::puts("Surface rigid scene capacity: PGS and TGS shared limits, rollback and retry passed");
    return true;
}
