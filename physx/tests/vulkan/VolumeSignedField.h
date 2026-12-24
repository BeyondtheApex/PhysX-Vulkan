// SPDX-License-Identifier: Apache-2.0
#pragma once

// Translation invariance, independent of the stock trajectory comparison.
// Raising the local origin by 1/8 exactly cancels a height of -32/256.
// A cyclic permutation rotates field +Y onto +X without trigonometric noise.
static bool signedVolumeField(PxPhysics& sdk,vk::Context& ctx)
{
    constexpr PxU32 frames=32,words=72;
    float reference[frames][words];
    float peak=0;
    for(PxU32 mode : {0u,1u,16u,17u,32u,33u,40u,41u})
    {
        for(PxU32 variant=0;variant<3;++variant)
        {
            ParticleSceneMaterials::Dispatcher dispatcher;
            PxSceneDesc desc(sdk.getTolerancesScale());
            desc.cpuDispatcher=&dispatcher;
            desc.gravity=PxVec3(-9.8125f,0,0);
            desc.filterShader=PxDefaultSimulationFilterShader;
            desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
            desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
            desc.broadPhaseType=PxBroadPhaseType::eGPU;
            struct World
            {
                PxScene* scene;
                PxRigidStatic* rigid=nullptr;
                PxDeformableVolume* body=nullptr;
                PxDeformableVolumeMesh* asset=nullptr;
                PxVec4 *x=nullptr,*v=nullptr,*c=nullptr,*r=nullptr;
                ~World()
                {
                    PxFreeVulkanVolumeHostMirror(x,v,c,r);
                    PX_RELEASE(body);
                    PX_RELEASE(asset);
                    PX_RELEASE(rigid);
                    PX_RELEASE(scene);
                }
            } w{PxCreateVulkanScene(sdk,desc,ctx)};
            if(!w.scene) return false;
            if(variant<2)
            {
                const PxU32 dim=mode<16?2:mode<32?5:19;
                const float step=dim==2?4.f:dim==5?1.f:.25f,half=.5f*(dim-1)*step;
                PxHeightFieldSample samples[19*19]={};
                for(PxU32 i=0;i<dim*dim;++i)
                {
                    samples[i].height=variant?-32:0;
                    if(mode>=16 && (i&1)) samples[i].setTessFlag();
                    if(mode>=40) samples[i].materialIndex1=PxHeightFieldMaterial::eHOLE;
                }
                PxHeightFieldDesc d;
                d.nbRows=d.nbColumns=dim;
                d.samples.data=samples;
                d.samples.stride=sizeof(*samples);
                auto* field=PxCreateHeightField(d,sdk.getPhysicsInsertionCallback());
                auto* mat=sdk.createMaterial(.4f,.075f,0);
                auto* shape=field && mat?sdk.createShape(PxHeightFieldGeometry(field,PxMeshGeometryFlags(),.00390625f,step,step),*mat,true):nullptr;
                PX_RELEASE(field);
                PX_RELEASE(mat);
                if(!shape) return false;
                float x=(variant?.125f:0.f)+(mode>=40?.03125f:0.f);
                shape->setLocalPose(PxTransform(PxVec3(x,2.25f-half,.1875f-half),PxQuat(-.5f,-.5f,-.5f,.5f)));
                shape->setRestOffset(.00390625f);
                w.rigid=sdk.createRigidStatic(PxTransform(PxIdentity));
                const bool ok=w.rigid && w.rigid->attachShape(*shape) && w.scene->addActor(*w.rigid);
                shape->release();
                if(!ok) return false;
            }
            w.body=PxCreateVulkanDeformableVolume(sdk,ctx);
            if(!w.body || !attachPartner(sdk,*w.scene,*w.body,0,mode,w.asset)) return false;
            PxDeformableVolumeExt::allocateAndInitializeHostMirror(*w.body,nullptr,w.x,w.v,w.c,w.r);
            if(!w.x || !w.v || !w.c || !w.r) return false;
            initializeFloorBody(*w.body,mode,w.x,w.v,w.c,w.r);
            for(PxU32 f=0;f<(variant==2?1u:frames);++f)
            {
                PxU32 error=0;
                if(!w.scene->simulate(1.f/128.f) || !w.scene->fetchResults(true,&error) || error) return false;
                const PxVulkanVolumeHostData host={w.x,w.v,w.c,w.r,4,4};
                if(!PxDownloadVulkanVolumeData(*w.body,host,PxDeformableVolumeDataFlag::eALL)) return false;
                const auto b=w.body->getWorldBounds(1.f);
                float data[words];
                std::memcpy(data,w.x,64);
                std::memcpy(data+16,w.v,64);
                std::memcpy(data+32,w.c,64);
                std::memcpy(data+48,w.r,64);
                std::memcpy(data+64,&b,24);
                data[70]=w.body->getWakeCounter();
                data[71]=w.body->isSleeping()?1.f:0.f;
                float normalSpeedDelta=0;
                for(PxU32 j=0;j<words;++j)
                {
                    if(!PxIsFinite(data[j])) return false;
                    if(!variant) reference[f][j]=data[j];
                    const float diff=PxAbs(data[j]-reference[f][j]);
                    if(variant==2)
                    {
                        if(j>=16 && j<32 && !(j%4)) normalSpeedDelta=PxMax(normalSpeedDelta,diff);
                        continue;
                    }
                    const bool exact=(j<64 && (j>=48 || j%4==3)) || j>=70;
                    if(diff>(exact?0.f:1.e-5f)) return false;
                    peak=PxMax(peak,diff);
                }
                // An empty scene cannot pass the equivalent-field check.
                if(variant==2 && normalSpeedDelta<=1.e-5f) return false;
            }
        }
    }
    std::printf("Volume signed field %u values, max %.9g, eight free-fall controls passed\n",8*frames*words,peak);
    return true;
}
