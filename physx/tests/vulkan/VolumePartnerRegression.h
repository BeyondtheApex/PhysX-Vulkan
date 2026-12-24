// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <vector>
static bool volumePartners(PxPhysics& sdk,vk::Context& ctx,const std::string& path,VolumePartner kind=VolumePartner::Volume,
                           PxU32* trajectoryDifferences=nullptr)
{
    const bool tetPair=kind==VolumePartner::TetPair;
    const bool sphere=kind==VolumePartner::Sphere,mixed=kind==VolumePartner::Mixed;
    const auto& test=volumeCases[PxU32(kind)];
    const bool filtered=kind==VolumePartner::Filtered,rigid=test.single;
    const char* name=test.flag;
    const bool interior=kind==VolumePartner::Interior;
    const bool anchorPair=kind==VolumePartner::AnchorPair;
    const bool fixedAnchor=kind==VolumePartner::Anchor || anchorPair;
    const bool compound=kind==VolumePartner::Compound;
    const bool moving=kind==VolumePartner::Moving;
    const bool dynamic=moving || kind==VolumePartner::Dynamic || compound;
    const PxU32 n=interior?729u:4u,words=dynamic?88:16*n+8,frames=interior?4u:32u;
    std::vector<float> ref(words),data(words);
    const bool terrain=kind==VolumePartner::Mesh || kind==VolumePartner::Field;
    const bool driverFilter=kind==VolumePartner::DriverFilter;
    const bool prescribed=kind==VolumePartner::Kinematic || driverFilter;
    const bool sdfPair=kind==VolumePartner::SdfPair;
    std::ifstream diagnosticTrace;
    float diagnostic[72]={};
    if(driverFilter) diagnosticTrace.open(path.substr(0,path.find_last_of("/\\")+1)+"volume-driver-field-mask-v1.ref",std::ios::binary);
    if(fixedAnchor && !anchorPair) diagnosticTrace.open(path.substr(0,path.find_last_of("/\\")+1)+"volume-anchor-identity-v1.ref",std::ios::binary);
    if(sdfPair) diagnosticTrace.open(path.substr(0,path.find_last_of("/\\")+1)+"volume-sdf-material-v1.ref",std::ios::binary);
    if(tetPair) diagnosticTrace.open(path.substr(0,path.find_last_of("/\\")+1)+"volume-tet-pair-repeat-v1.ref",std::ios::binary);
    PxU32 outside=0,checked=0,repeatOutside=0;
    float repeatPeak=0;
    float maximum=0;
    std::ifstream trace(path.substr(0,path.find_last_of("/\\")+1)+test.trace,std::ios::binary);
    for(PxU32 trial=0;trial<test.modes;++trial)
    {
        const PxU32 mode=trial+(anchorPair?32:0);
        ParticleSceneMaterials::Dispatcher dispatcher;
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.gravity=rigid?PxVec3(-9.8125f,0,0):PxVec3(0,-9.8125f,0);
        desc.cpuDispatcher=&dispatcher;
        const bool third=!tetPair && !rigid && !mixed && mode<2;
        desc.filterShader=PxDefaultSimulationFilterShader;
        // Instances with identical initial state touch the same rigid shape,
        // while the filter excludes volume-volume interaction.
        const bool twin=rigid && !fixedAnchor && !dynamic && !driverFilter && !interior && !filtered && (!terrain || mode<16) &&
                        (mode%16<(prescribed?4u:2u));
        const PxU32 compared=rigid && !twin && !anchorPair?1u:2u;
        if(third || twin || anchorPair || (tetPair && (mode&32))) desc.filterShader=suppressVolumeTwins;
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
        desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
        desc.broadPhaseType=PxBroadPhaseType::eGPU;
        struct SceneOwner { PxScene* scene; ~SceneOwner(){ PX_RELEASE(scene); } } scene{PxCreateVulkanScene(sdk,desc,ctx)};
        if(!scene.scene) return false;
        struct Owner { PxRigidStatic* body; ~Owner(){ PX_RELEASE(body); } };
        Owner floor{},ball{};
        struct Driver { PxRigidDynamic* body; ~Driver(){ PX_RELEASE(body); } } driver{
            moving?anchorDriver(sdk,*scene.scene,mode):dynamic?volumeDynamic(sdk,*scene.scene,mode,compound):prescribed?volumeDriver(sdk,*scene.scene,driverFilter?(mode/8)*16:mode):nullptr},peer{};
        if(driverFilter && !volumeCompanion(sdk,*scene.scene,mode,floor.body,peer.body)) return false;
        if(fixedAnchor)
        {
            if(!anchorObstacles(sdk,*scene.scene,kind,mode,floor.body,ball.body)) return false;
        }
        else if((prescribed || dynamic)?!driver.body:!volumeObstacles(sdk,*scene.scene,kind,mode,floor.body,ball.body)) return false;
        struct Actor
        {
            PxDeformableVolume* body=nullptr;
            PxDeformableVolumeMesh* asset=nullptr;
            PxVec4 *p=nullptr,*v=nullptr,*c=nullptr,*r=nullptr;
            ~Actor(){ PxFreeVulkanVolumeHostMirror(p,v,c,r); PX_RELEASE(body); PX_RELEASE(asset); }
        } actors[3];
        for(PxU32 i=0;i<(third?3u:compared);++i)
        {
            auto& a=actors[i];
            a.body=PxCreateVulkanDeformableVolume(sdk,ctx);
            if(!a.body || !attachPartner(sdk,*scene.scene,*a.body,rigid?0:i%2,(interior || prescribed || dynamic || fixedAnchor)?mode%2:mode,a.asset,interior)) return false;
            if(tetPair && mode>=64) a.body->setSolverIterationCounts(i?5:(mode&8)?10:6,2);
            if(prescribed && mode>=128) a.body->setSolverIterationCounts(5,2);
            PxDeformableVolumeExt::allocateAndInitializeHostMirror(*a.body,nullptr,a.p,a.v,a.c,a.r);
            if(!a.p || !a.v || !a.c || !a.r) return false;
            if(interior) initializePartner(*a.body,0,0,a.p,a.v,a.c,a.r);
            else if(rigid) initializeFloorBody(*a.body,(filtered || prescribed || dynamic || fixedAnchor)?mode&1:mode,a.p,a.v,a.c,a.r);
            else initializePartner(*a.body,i%2,tetPair?mode%16:mode,a.p,a.v,a.c,a.r);
            if(tetPair || twin || anchorPair || (third && i!=1)) a.body->getShape()->setSimulationFilterData(PxFilterData(0,0,1,0));
        }
        struct Anchor { PxDeformableAttachment* object=nullptr; ~Anchor(){ PX_RELEASE(object); } } anchor,extra;
        if(tetPair)
        {
            anchor.object=attachVolumes(sdk,*actors[0].body,*actors[1].body,mode);
            if(!anchor.object) return false;
            PxActor *a=nullptr,*b=nullptr;
            anchor.object->getActors(a,b);
            const PxU32 first=(mode>>4)&1;
            if(a!=actors[first].body || b!=actors[1-first].body) return false;
        }
        if(fixedAnchor || moving)
        {
            PxRigidActor* endpoint=moving?static_cast<PxRigidActor*>(driver.body):floor.body;
            anchor.object=anchorVolume(sdk,*actors[0].body,endpoint,actors[0].p,mode);
            if(!anchor.object || anchor.object->userData) return false;
            anchor.object->userData=actors;
            // For half the world-tetrahedron cases, drive the second target
            // directly in world space against the CUDA identity-static control.
            auto* other=worldTet(mode) && (mode&8)?nullptr:floor.body;
            if(anchorPair && !(extra.object=anchorVolume(sdk,*actors[1].body,other,actors[1].p,mode^8))) return false;
            PxActor *a=nullptr,*b=nullptr;
            anchor.object->getActors(a,b);
            if((mode&8)?(a!=endpoint || b!=actors[0].body):(a!=actors[0].body || b!=endpoint)) return false;
        }
        struct Filter { PxDeformableElementFilter* object=nullptr; ~Filter(){ PX_RELEASE(object); } } filter,duplicate;
        const auto ends=[&](PxDeformableVolume* v,PxRigidActor* s) {
            PxActor *x=nullptr,*y=nullptr;
            if(!filter.object) return false;
            filter.object->getActors(x,y);
            return (mode&4)?(x==s && y==v):(x==v && y==s);
        };
        const bool masked=compound && mode>=80;
        if(masked)
        {
            filter.object=filterRigid(sdk,*actors[0].body,*driver.body,mode);
            duplicate.object=filterRigid(sdk,*actors[0].body,*driver.body,mode^4);
            if(!duplicate.object || !ends(actors[0].body,driver.body)) return false;
        }
        if(driverFilter)
        {
            PxRigidActor* target=(mode&4)?(peer.body?static_cast<PxRigidActor*>(peer.body):floor.body):driver.body;
            filter.object=filterRigid(sdk,*actors[0].body,*target,mode);
            duplicate.object=filterRigid(sdk,*actors[0].body,*target,mode^4);
            if(!duplicate.object || !ends(actors[0].body,target)) return false;
        }
        if(filtered)
        {
            filter.object=filterRigid(sdk,*actors[0].body,*floor.body,mode);
            duplicate.object=filterRigid(sdk,*actors[0].body,*floor.body,mode^4);
            if(!duplicate.object || !ends(actors[0].body,floor.body)) return false;
        }
        if(!tetPair && !rigid && mode>=16)
        {
            filter.object=filterPartners(sdk,*actors[0].body,*actors[1].body,mode);
            if(!filter.object) return false;
            PxActor *a=nullptr,*b=nullptr;
            filter.object->getActors(a,b);
            if(a!=actors[1].body || b!=actors[0].body) return false;
        }
        if(third)
        {
            // The tip's wildcard excludes the extra target only. The two
            // targets are suppressed by the scene filter shader.
            filter.object=filterPartners(sdk,*actors[2].body,*actors[1].body,2);
            if(!filter.object) return false;
        }
        float peak=0;
        for(PxU32 f=0;f<frames;++f)
        {
            if(anchorPair && f==3 && floor.body)
            {
                scene.scene->removeActor(*floor.body);
                if(!scene.scene->addActor(*floor.body)) return false;
            }
            if(anchorPair && f==24 && mode>=56)
            {
                // Both attachments become inert even though their objects
                // outlive the static actor. A null endpoint must not rebind to world.
                PX_RELEASE(floor.body);
                PxActor *a=nullptr,*b=nullptr;
                anchor.object->getActors(a,b);
                if(a || b!=actors[0].body) return false;
                extra.object->getActors(a,b);
                if(a!=actors[1].body || b) return false;
            }
            if(moving && !moveEndpoint(*scene.scene,*driver.body,mode,f)) return false;
            if(tetPair && f==20) PX_RELEASE(anchor.object);
            if(!tetPair && anchor.object && (f<24 || (f==24 && !(anchorPair && mode>=56))))
            {
                if(anchor.object->userData!=actors) return false;
                moveAnchor(anchor.object,(moving || anchorPair)?mode|16:mode,f);
                if(extra.object) moveAnchor(extra.object,mode|16,f);
            }
            if(masked && f==1)
            {
                PX_RELEASE(duplicate.object);
                scene.scene->removeActor(*driver.body);
                if(!scene.scene->addActor(*driver.body)) return false;
            }
            if(filtered)
            {
                if(f==1) PX_RELEASE(duplicate.object);
                if(!(mode&8) && f==1) scene.scene->removeActor(*floor.body);
                if(!(mode&8) && f==3 && !scene.scene->addActor(*floor.body)) return false;
            }
            if(kind==VolumePartner::HullPair || kind==VolumePartner::SdfPair)
            {
                if(f==8) scene.scene->removeActor(*ball.body);
                if(f==12 && !scene.scene->addActor(*ball.body)) return false;
            }
            if(!third && f==4) PX_RELEASE(filter.object);
            if(driverFilter)
            {
                if(f==1)
                {
                    PX_RELEASE(duplicate.object);
                    // Reinsert the moving endpoint with its filter live.
                    // Subsequent contact queries must not reuse a stale node.
                    if(!(mode&4))
                    {
                        scene.scene->removeActor(*driver.body);
                        if(!scene.scene->addActor(*driver.body)) return false;
                    }
                }
                moveDrivers(driver.body,floor.body,peer.body,mode,f);
            }
            else if(prescribed && driver.body) driveVolume(*driver.body,mode,f);
            if(third && f==3) scene.scene->removeActor(*actors[2].body);
            if(third && f==7 && !scene.scene->addActor(*actors[2].body)) return false;
            if(third && f==11)
            {
                PX_RELEASE(actors[2].body);
                PxActor *a=nullptr,*b=actors[0].body;
                filter.object->getActors(a,b);
                if(a!=actors[1].body || b) return false;
                PX_RELEASE(filter.object);
            }
            PxU32 status=0;
            if(!scene.scene->simulate(1.f/128.f) || !scene.scene->fetchResults(true,&status) || status) return false;
            if(third && f==0)
            {
                auto& a=actors[2];
                const PxVulkanVolumeHostData view={a.p,a.v,a.c,a.r,n,n};
                if(!PxDownloadVulkanVolumeData(*a.body,view,PxDeformableVolumeDataFlag::eALL)) return false;
                for(PxU32 j=0;j<4;++j)
                    if(!a.v[j].isFinite() || PxAbs(a.v[j].z)>1.e-5f) return false;
            }
            for(PxU32 i=0;i<compared;++i)
            {
                auto& a=actors[i];
                const PxVulkanVolumeHostData view={a.p,a.v,a.c,a.r,n,n};
                if(!PxDownloadVulkanVolumeData(*a.body,view,PxDeformableVolumeDataFlag::eALL)) return false;
                auto b=a.body->getWorldBounds(1.f);
                if((!twin || !i) && !trace.read(reinterpret_cast<char*>(ref.data()),words*sizeof(float))) return false;
                const bool fieldMask=driverFilter && mode>=48 && mode<52;
                if((tetPair || sdfPair || fieldMask || (fixedAnchor && !anchorPair)) && (!twin || !i) && !diagnosticTrace.read(reinterpret_cast<char*>(diagnostic),sizeof(diagnostic))) return false;
                std::memcpy(data.data(),a.p,16*n);
                std::memcpy(data.data()+4*n,a.v,16*n);
                std::memcpy(data.data()+8*n,a.c,16*n);
                std::memcpy(data.data()+12*n,a.r,16*n);
                std::memcpy(data.data()+16*n,&b,24);
                data[16*n+6]=a.body->getWakeCounter();
                data[16*n+7]=a.body->isSleeping()?1.f:0.f;
                if(dynamic) dynamicState(*driver.body,data.data()+72);
                for(PxU32 j=0;j<words;++j)
                {
                    const float err=PxAbs(data[j]-ref[j]);
                    // Report the full dense trajectory separately. With three
                    // or more contacts, both GPU schedules can change the FP32
                    // accumulation order between otherwise identical runs.
                    const bool dense=terrain && mode>=16;
                    // The stock SDF writer leaves the material index unset.
                    // Compare all components against both captures. A stock
                    // mismatch still fails the run after subsequent suites.
                    // The heightfield kernel skips the filter lookup. Check
                    // shape suppression separately for those four cases.
                    if(sdfPair || fieldMask || (fixedAnchor && !anchorPair))
                    {
                        const float delta=PxAbs(data[j]-diagnostic[j]);
                        if(!PxIsFinite(delta) || delta>1.e-5f)
                        {
                            std::printf("%s diagnostic mismatch mode %u frame %u actor %u word %u got %.9g expected %.9g\n",
                                        name,mode,f,i,j,data[j],diagnostic[j]);
                            return false;
                        }
                    }
                    if(tetPair)
                    {
                        // Two independent stock runs. Count both, never select
                        // the nearer value or normalize the reference data.
                        const float d=PxAbs(data[j]-diagnostic[j]);
                        if(!PxIsFinite(d)) return false;
                        repeatPeak=PxMax(repeatPeak,d);
                        if(d>1.e-5f) ++repeatOutside;
                    }
                    if(tetPair || ((terrain || sdfPair || driverFilter || (fixedAnchor && !anchorPair)) && i==0))
                    {
                        ++checked;
                        maximum=PxMax(maximum,err);
                        if(err>1.e-5f) ++outside;
                    }
                    // Stock world-tetrahedron attachments continue to constrain
                    // the volume after release. Still account for every mismatch.
                    const bool released=fixedAnchor && !anchorPair && worldTet(mode) && f>=24;
                    const bool invariant=(j<64 && (j>=48 || (j%4)==3)) || j>=70;
                    if(!PxIsFinite(err) || (err>1.e-5f && ((!tetPair && !dense && !sdfPair && !fieldMask && !released) || invariant)))
                    {
                        std::printf("volume %s mismatch mode %u frame %u actor %u word %u got %.9g expected %.9g\n",name,mode,f,i,j,data[j],ref[j]);
                        return false;
                    }
                    peak=PxMax(peak,err);
                }
            }
        }
        if(anchorPair && mode>=56)
        {
            PX_RELEASE(actors[0].body);
            PxActor *a=actors[1].body,*b=a;
            anchor.object->getActors(a,b);
            if(a || b) return false;
        }
        if((driverFilter || masked) && driver.body)
        {
            auto& volume=actors[0].body;
            filter.object=filterRigid(sdk,*volume,*driver.body,mode);
            if(!ends(volume,driver.body)) return false;
            scene.scene->removeActor(*driver.body);
            if(!scene.scene->addActor(*driver.body)) return false;
            if(mode&1)
            {
                PX_RELEASE(driver.body);
                if(!ends(volume,nullptr)) return false;
            }
            PX_RELEASE(volume);
            if(!ends(nullptr,driver.body)) return false;
            PX_RELEASE(driver.body);
            if(!ends(nullptr,nullptr)) return false;
        }
        if(filtered)
        {
            auto& body=actors[0].body;
            filter.object=filterRigid(sdk,*body,*floor.body,mode);
            if(!ends(body,floor.body)) return false;
            struct Aggregate { PxAggregate* ptr=nullptr; ~Aggregate(){ PX_RELEASE(ptr); } } agg;
            if(mode&8)
            {
                scene.scene->removeActor(*floor.body);
                agg.ptr=sdk.createAggregate(2,2,PxGetAggregateFilterHint(PxAggregateType::eSTATIC,false));
                if(!agg.ptr || !agg.ptr->addActor(*floor.body)) return false;
            }
            if(mode&1)
            {
                PX_RELEASE(floor.body);
                if(!ends(body,nullptr)) return false;
            }
            PX_RELEASE(body);
            if(!ends(nullptr,floor.body)) return false;
            PX_RELEASE(floor.body);
            if(!ends(nullptr,nullptr) || (agg.ptr && agg.ptr->getNbActors()!=0)) return false;
        }
        std::printf("Volume %s mode %u max %.9g\n",name,mode,peak);
    }
    const PxU32 bytes=test.modes*frames*(rigid && !anchorPair?1:2)*words*sizeof(float);
    if(trace.tellg()!=bytes || trace.peek()!=std::char_traits<char>::eof() || trace.bad()) return false;
    if(tetPair)
    {
        if(checked!=589824 || diagnosticTrace.tellg()!=bytes ||
           diagnosticTrace.peek()!=std::char_traits<char>::eof() || diagnosticTrace.bad()) return false;
        std::printf("Volume tetpair full: %u/%u above 1e-5, max %.9g, parity %s\n",
                    outside,checked,maximum,outside?"FAILED":"passed");
        std::printf("Volume tetrepeat full: %u/%u above 1e-5, max %.9g, parity %s\n",
                    repeatOutside,checked,repeatPeak,repeatOutside?"FAILED":"passed");
        if(!trajectoryDifferences) return !outside && !repeatOutside;
        *trajectoryDifferences+=outside+repeatOutside;
        return true;
    }
    if(interior)
    {
        std::puts("Volume interior: 3072 tetrahedra, 40 CUDA frames, 466880 components passed");
        return true;
    }
    if(anchorPair)
    {
        std::puts("Volume anchor pairs: 1024 CUDA frames, 147456 components, shared contacts and endpoint lifetime passed");
        return true;
    }
    if(compound)
    {
        std::puts("Volume compound: 5120 CUDA frames, 450560 components, two shapes, filters and reinsertion passed");
        return true;
    }
    if(moving)
    {
        std::puts("Volume moving attachments: 6144 CUDA frames, 540672 components, two-way impulses, wakeup and reinsertion passed");
        return true;
    }
    if(dynamic)
    {
        std::puts("Volume dynamic: 4096 CUDA frames, 360448 components, two-way impulses, sleep and active iteration counts passed");
        return true;
    }
    if(prescribed && !driverFilter)
    {
        std::puts("Volume kinematic: 5120 CUDA frames, 368640 components, 8 geometries, rotation, locks and settling passed");
        return true;
    }
    if(terrain || sdfPair || driverFilter || fixedAnchor)
    {
        if(checked!=((driverFilter || fixedAnchor)?147456u:sdfPair?36864u:110592u)) return false;
        if(driverFilter)
        {
            if(diagnosticTrace.tellg()!=36864 || diagnosticTrace.peek()!=std::char_traits<char>::eof() || diagnosticTrace.bad()) return false;
            std::puts("Volume driver filters: 1920 CUDA frames, 128 shape mask diagnostic frames and actor release passed");
        }
        else if(fixedAnchor)
        {
            if(diagnosticTrace.tellg()!=bytes || diagnosticTrace.peek()!=std::char_traits<char>::eof() || diagnosticTrace.bad()) return false;
            std::puts("Volume anchors: 2048 CUDA identity frames, 147456 components, both endpoint orders and release passed");
        }
        else if(sdfPair)
        {
            if(diagnosticTrace.tellg()!=bytes || diagnosticTrace.peek()!=std::char_traits<char>::eof() || diagnosticTrace.bad()) return false;
            std::puts("Volume SDF instances: 512 CUDA material diagnostic frames, 36864 components passed");
        }
        else std::printf("Volume %s sparse: 512 CUDA frames, 36864 components passed\n",name);
        std::printf("Volume %s full: %u/%u above 1e-5, max %.9g, parity %s\n",
                    name,outside,checked,maximum,outside?"FAILED":"passed");
        if(!trajectoryDifferences) return outside==0;
        *trajectoryDifferences+=outside;
        return true;
    }
    if(filtered)
    {
        std::puts("Volume static filters: 512 CUDA frames, 36864 components, duplicate filters, reinsertion and release passed");
        return true;
    }
    if(mixed)
    {
        std::puts("Volume mixed contacts: 768 CUDA frames, 110592 components, two volumes, plane and sphere passed");
        return true;
    }
    if(kind==VolumePartner::Sdf)
    {
        std::puts("Volume SDF: 2048 CUDA frames, 147456 components, dense and sparse 8/16/32 passed");
        return true;
    }
    if(kind==VolumePartner::Hull)
    {
        std::puts("Volume convex hulls: 2048 CUDA frames, 147456 components, rotated scales and 64 vertices passed");
        return true;
    }
    if(kind==VolumePartner::HullPair)
    {
        std::puts("Volume hull instances: 512 CUDA frames, 36864 components, shared meshes and reinsertion passed");
        return true;
    }
    if(kind==VolumePartner::Box)
    {
        std::puts("Volume boxes: 1536 CUDA frames, 110592 components, rotated faces and penetrating boxes passed");
        return true;
    }
    if(kind==VolumePartner::Capsule)
    {
        std::puts("Volume capsules: 1536 CUDA frames, 110592 components, tilted axes and penetrating cores passed");
        return true;
    }
    if(sphere)
    {
        std::puts("Volume spheres: 1152 CUDA frames, 82944 components, face, edge and interior contacts passed");
        return true;
    }
    if(rigid)
    {
        std::puts("Volume planes: 1024 CUDA frames, 73728 components, rotated planes and four friction modes passed");
        return true;
    }
    std::puts("Volume isolation: scene filtering, third volume removal, reinsertion and filter lifetime passed");
    std::puts("Volume partners: 768 CUDA frames, 110592 components, PGS and TGS with unequal iterations passed");
    return true;
}

static bool tetPairLifetime(PxPhysics& sdk,vk::Context& ctx,Errors& errors)
{
    for(PxU32 mode=0;mode<2;++mode)
    {
        ParticleSceneMaterials::Dispatcher dispatcher;
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.cpuDispatcher=&dispatcher;
        desc.filterShader=suppressVolumeTwins;
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
        desc.solverType=mode?PxSolverType::eTGS:PxSolverType::ePGS;
        desc.broadPhaseType=PxBroadPhaseType::eGPU;
        struct Owner { PxScene* scene; ~Owner(){ PX_RELEASE(scene); } } owner{PxCreateVulkanScene(sdk,desc,ctx)};
        if(!owner.scene) return false;
        auto& scene=*owner.scene;
        struct Volume
        {
            PxDeformableVolume* body=nullptr;
            PxDeformableVolumeMesh* asset=nullptr;
            PxVec4 *p=nullptr,*v=nullptr,*c=nullptr,*r=nullptr;
            ~Volume(){ PxFreeVulkanVolumeHostMirror(p,v,c,r); PX_RELEASE(body); PX_RELEASE(asset); }
        } actors[3];
        for(PxU32 i=0;i<3;++i)
        {
            auto& a=actors[i];
            a.body=PxCreateVulkanDeformableVolume(sdk,ctx);
            if(!a.body || !attachPartner(sdk,scene,*a.body,i%2,mode,a.asset)) return false;
            a.body->getShape()->setSimulationFilterData(PxFilterData(0,0,1,0));
            PxDeformableVolumeExt::allocateAndInitializeHostMirror(*a.body,nullptr,a.p,a.v,a.c,a.r);
            if(!a.p || !a.v || !a.c || !a.r) return false;
            initializePartner(*a.body,i%2,mode,a.p,a.v,a.c,a.r);
        }
        auto step=[&](){
            PxU32 status=0;
            return scene.simulate(1.f/128.f) && scene.fetchResults(true,&status) && !status && !errors.failed;
        };
        auto& tip=actors[1].body;
        struct Link { PxDeformableAttachment* handle; ~Link(){ PX_RELEASE(handle); } };
        struct Point { PxU32 id; PxVec4 a,b; };
        Point points[2]={{0,tetWeights(*actors[0].body,PxVec4(.5f,.25f,.25f,0)),tetWeights(*tip,PxVec4(1,0,0,0))},
                         {1,tetWeights(*actors[0].body,PxVec4(.5625f,.234375f,.203125f,0)),tetWeights(*tip,PxVec4(.875f,0,.125f,0))}};
        PxDeformableAttachmentData d;
        d.actor[0]=actors[0].body;
        d.actor[1]=tip;
        d.type[0]=d.type[1]=PxDeformableAttachmentTargetType::eTETRAHEDRON;
        d.indices[0]=d.indices[1]={&points[0].id,sizeof(Point),2};
        d.coords[0]={&points[0].a,sizeof(Point),2};
        d.coords[1]={&points[0].b,sizeof(Point),2};
        errors.expectedCode=PxErrorCode::eINVALID_PARAMETER;
        errors.expected="Invalid simulation tetrahedron";
        Link first{sdk.createDeformableAttachment(d)};
        if(first.handle || errors.expected || errors.failed) return false;
        points[1].id=0;
        d.coords[1].stride=4;
        errors.expected="Expected matching tetrahedron";
        first.handle=sdk.createDeformableAttachment(d);
        if(first.handle || errors.expected || errors.failed) return false;
        errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
        d.coords[1].stride=sizeof(Point);
        first.handle=sdk.createDeformableAttachment(d);
        points[1].id=1;
        if(!first.handle || !step()) return false;
        scene.removeActor(*tip);
        Link second{attachVolumes(sdk,*actors[2].body,*tip,16)};
        if(!second.handle || !step() || !scene.addActor(*tip) || !step()) return false;
        for(PxU32 i=0;i<3;i+=2)
        {
            auto& a=actors[i];
            const PxVulkanVolumeHostData view={a.p,a.v,a.c,a.r,4,4};
            if(!PxDownloadVulkanVolumeData(*a.body,view,PxDeformableVolumeDataFlag::eALL) ||
               !a.v[0].isFinite() || PxAbs(a.v[0].z)<1.e-6f) return false;
        }
        PX_RELEASE(tip);
        PxActor *a=nullptr,*b=nullptr;
        first.handle->getActors(a,b);
        if(a!=actors[0].body || b) return false;
        second.handle->getActors(a,b);
        if(a || b!=actors[2].body || !step()) return false;
        PX_RELEASE(first.handle);
        PX_RELEASE(second.handle);
        if(!step()) return false;
    }
    std::puts("Volume tetrahedron attachments: strided endpoints, three volumes, reinsertion and destruction passed");
    return true;
}

static bool volumeGuard(PxPhysics& sdk,vk::Context& ctx,Errors& errors)
{
    for(PxU32 mode=0;mode<24;++mode)
    {
        const bool overflow=(mode&2)!=0,dynamic=mode>=16;
        const VolumePartner kind=mode>=12?VolumePartner::SdfPair:mode>=8?VolumePartner::Field:mode>=4?VolumePartner::Mesh:VolumePartner::Plane;
        const PxU32 capacity=mode>=12?2u:mode>=8?34u:mode>=4?4u:3u;
        ParticleSceneMaterials::Dispatcher dispatcher;
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.gravity=PxVec3(-9.8125f,0,0);
        desc.cpuDispatcher=&dispatcher;
        desc.filterShader=PxDefaultSimulationFilterShader;
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
        desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
        desc.broadPhaseType=PxBroadPhaseType::eGPU;
        desc.gpuDynamicsConfig.maxDeformableVolumeContacts=capacity-PxU32(overflow);
        struct Trial
        {
            PxScene* scene=nullptr;
            PxRigidStatic *floor=nullptr,*second=nullptr;
            PxRigidDynamic* driver=nullptr;
            PxDeformableVolumeMesh* asset=nullptr;
            PxDeformableVolume* body=nullptr;
            PxVec4 *p=nullptr,*v=nullptr,*c=nullptr,*r=nullptr;
            ~Trial()
            {
                PxFreeVulkanVolumeHostMirror(p,v,c,r);
                PX_RELEASE(body);
                PX_RELEASE(asset);
                PX_RELEASE(second);
                PX_RELEASE(driver);
                PX_RELEASE(floor);
                PX_RELEASE(scene);
            }
        } t;
        t.scene=PxCreateVulkanScene(sdk,desc,ctx);
        if(!t.scene) return false;
        float before[16]={};
        if(dynamic)
        {
            t.driver=volumeDynamic(sdk,*t.scene,4+(mode&1),true);
            if(!t.driver) return false;
            t.driver->setWakeCounter(.875f);
            dynamicState(*t.driver,before);
        }
        else if(mode>=12)
        {
            if(!volumeObstacles(sdk,*t.scene,kind,mode&1,t.floor,t.second)) return false;
        }
        else t.floor=volumeGround(sdk,*t.scene,mode>=8?32:mode>=4?16:0,kind);
        t.body=PxCreateVulkanDeformableVolume(sdk,ctx);
        if(!t.body || (!dynamic && !t.floor) || !attachPartner(sdk,*t.scene,*t.body,0,mode,t.asset)) return false;
        PxDeformableVolumeExt::allocateAndInitializeHostMirror(*t.body,nullptr,t.p,t.v,t.c,t.r);
        if(!t.p || !t.v || !t.c || !t.r) return false;
        initializeFloorBody(*t.body,mode&1,t.p,t.v,t.c,t.r);
        PxVec4 initial[16];
        const PxVulkanVolumeHostData view={t.p,t.v,t.c,t.r,4,4};
        if(!PxDownloadVulkanVolumeData(*t.body,view,PxDeformableVolumeDataFlag::eALL)) return false;
        std::memcpy(initial,t.p,64);
        std::memcpy(initial+4,t.v,64);
        std::memcpy(initial+8,t.c,64);
        std::memcpy(initial+12,t.r,64);
        PxU32 status=0;
        struct Pin { PxDeformableAttachment* object=nullptr; ~Pin(){ PX_RELEASE(object); } } pin;
        if(mode<4)
        {
            using Type=PxDeformableAttachmentTargetType;
            PxDeformableAttachmentData d;
            d.type[0]=Type::eVERTEX;
            d.type[1]=Type::eWORLD;
            d.actor[0]=t.body;
            PxU32 vertex=4;
            d.indices[0]={&vertex,0,1};
            d.coords[1]={initial,0,1};
            errors.expectedCode=PxErrorCode::eINVALID_PARAMETER;
            errors.expected="Invalid simulation element";
            if(sdk.createDeformableAttachment(d) || errors.expected || errors.failed) return false;
            vertex=0;
            d.coords[1].stride=8;
            errors.expected="Invalid attachment pose, count, stride";
            if(sdk.createDeformableAttachment(d) || errors.expected || errors.failed) return false;
            d.coords[1].stride=0;
            pin.object=sdk.createDeformableAttachment(d);
            if(!pin.object) return false;
            errors.expected="Invalid attachment pose";
            pin.object->updatePose(PxTransform(PxVec3(0),PxQuat(0,0,0,0)));
            if(errors.expected || errors.failed) return false;
            errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
        }
        if(mode>=20)
        {
            pin.object=anchorVolume(sdk,*t.body,t.driver,t.p,6);
            if(!pin.object) return false;
        }
        if(overflow)
        {
            // A completed fetch can report a failed step. The error code
            // and callback must agree, and the published arrays stay intact.
            errors.expectedCode=PxErrorCode::eINTERNAL_ERROR;
            errors.expected=dynamic?"coupled volume solve (status 16777216)":"deformable volume solve (status 16777216)";
            if(!t.scene->simulate(1.f/128.f) || !t.scene->fetchResults(true,&status) ||
               status!=PxErrorCode::eINTERNAL_ERROR || errors.expected || errors.failed) return false;
            errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
        }
        else if(!dynamic)
        {
            auto* mat=sdk.createMaterial(.3f,.2f,0.f);
            if(!mat) return false;
            // Trigger-only shapes are legal in FEM scenes. Use a convex
            // mesh cooked without GPU data for the three preflight errors.
            const PxVec3 points[]={{0,1,0},{1,0,0},{0,0,1},{0,0,0}};
            PxCookingParams params(sdk.getTolerancesScale());
            params.buildGPUData=false;
            PxConvexMeshDesc hull;
            hull.points.data=points;
            hull.points.count=4;
            hull.points.stride=sizeof(PxVec3);
            hull.flags=PxConvexFlag::eCOMPUTE_CONVEX;
            auto* mesh=PxCreateConvexMesh(params,hull,sdk.getPhysicsInsertionCallback());
            auto* shape=mesh && !mesh->isGpuCompatible()?sdk.createShape(PxConvexMeshGeometry(mesh),*mat,true):nullptr;
            PX_RELEASE(mesh);
            auto rejected=[&]() {
                if(t.scene->simulate(1.f/128.f))
                {
                    t.scene->fetchResults(true);
                    return false;
                }
                return !errors.expected && !errors.failed;
            };
            mat->release();
            if(!shape || !t.floor->attachShape(*shape)) return false;
            errors.expected="Unsupported Vulkan static geometry";
            if(!rejected()) return false;
            t.floor->detachShape(*shape);
            if(mode<4)
            {
                struct Driver { PxRigidDynamic* body; ~Driver(){ PX_RELEASE(body); } } driver{
                    sdk.createRigidDynamic(PxTransform(PxVec3(100,0,0)))};
                if(!driver.body || !driver.body->attachShape(*shape)) return false;
                driver.body->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
                if(!t.scene->addActor(*driver.body)) return false;
                errors.expected="Unsupported Vulkan rigid geometry";
                if(!rejected()) return false;
                driver.body->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,false);
                errors.expected="Unsupported Vulkan rigid geometry";
                if(!rejected()) return false;
            }
            shape->release();
        }
        if(!PxDownloadVulkanVolumeData(*t.body,view,PxDeformableVolumeDataFlag::eALL) ||
           std::memcmp(initial,t.p,64) || std::memcmp(initial+4,t.v,64) ||
           std::memcmp(initial+8,t.c,64) || std::memcmp(initial+12,t.r,64)) return false;
        if(!overflow && (!t.scene->simulate(1.f/128.f) || !t.scene->fetchResults(true,&status) || status)) return false;
        if(dynamic)
        {
            float after[16];
            dynamicState(*t.driver,after);
            if(overflow)
            {
                if(std::memcmp(before,after,sizeof(before))) return false;
            }
            else
            {
                if(!PxIsFinite(after[7]) || !(after[13]<before[13])) return false;
                if(mode<20 && !(after[7]<0)) return false;
                // CUDA two-shape control, two pins on tetrahedron 0. TGS
                // reverses the sign compared to the contact-only control.
                const float expected=(mode&1)?.207538605f:-.314139128f;
                if(mode>=20 && PxAbs(after[7]-expected)>1.e-5f) return false;
            }
            if(mode>=20)
            {
                if(!overflow)
                {
                    t.driver->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
                    t.driver->setKinematicTarget(t.driver->getGlobalPose());
                    if(!t.scene->simulate(1.f/128.f) || !t.scene->fetchResults(true,&status) || status) return false;
                    t.driver->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,false);
                    t.driver->wakeUp();
                    if(!t.scene->simulate(1.f/128.f) || !t.scene->fetchResults(true,&status) || status) return false;
                }
                PxActor *a=nullptr,*b=nullptr;
                PX_RELEASE(t.driver);
                pin.object->getActors(a,b);
                if(a!=t.body || b) return false;
                if(overflow)
                {
                    errors.expectedCode=PxErrorCode::eINTERNAL_ERROR;
                    errors.expected="Scene state is corrupted";
                    if(t.scene->simulate(1.f/128.f) || errors.expected || errors.failed) return false;
                    errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
                    continue;
                }
                if(!t.scene->simulate(1.f/128.f) || !t.scene->fetchResults(true,&status) || status) return false;
            }
        }
    }
    std::puts("Volume geometry: rejected hull without GPU data on static, kinematic and dynamic actors");
    std::puts("Volume attachment capacity: two-way overflow isolation, mode switch and endpoint destruction passed");
    std::puts("Volume dynamic capacity: two contacts, exact fit and overflow without partial publication passed");
    std::puts("Volume SDF capacity: 2 contacts, exact fit, overflow and publication passed");
    std::puts("Volume mesh and field capacity: 4 and 34 contacts, exact fit, overflow and publication passed");
    std::puts("Volume plane capacity: exact fit, overflow, publication and reversible preflight passed");
    return true;
}
