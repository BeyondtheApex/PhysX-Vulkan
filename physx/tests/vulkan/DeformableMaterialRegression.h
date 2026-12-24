// SPDX-License-Identifier: Apache-2.0
// Exercise independent tables with changes queued on different scenes.
static bool testDeformableMaterials(PxPhysics& physics,DeviceContext& context)
{
    if(physics.getNbDeformableVolumeMaterials() || physics.getNbDeformableSurfaceMaterials()) return false;
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=filter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    auto createScene=[&]() {
#ifdef TEST_CUDA
        desc.cudaContextManager=&context;
        return physics.createScene(desc);
#else
        return PxCreateVulkanScene(physics,desc,context);
#endif
    };
    constexpr PxU32 count=257;
    PxDeformableVolumeMaterial* volume[count]={};
    PxDeformableSurfaceMaterial* surface[count]={};
    PxScene* scenes[2]={};
    auto create=[&](PxU32 i) {
        auto* v=volume[i]=physics.createDeformableVolumeMaterial(25000.f+i,.32f,.25f,.003f);
        auto* s=surface[i]=physics.createDeformableSurfaceMaterial(10000.f+i,.27f,.5f,.04f,15.f,.006f,.015f);
        return v && s && v->getConcreteType()==PxConcreteType::eDEFORMABLE_VOLUME_MATERIAL &&
               s->getConcreteType()==PxConcreteType::eDEFORMABLE_SURFACE_MATERIAL &&
               v->getReferenceCount()==1 && s->getReferenceCount()==1 &&
               v->getYoungsModulus()==25000.f+i && v->getPoissons()==.32f && v->getDynamicFriction()==.25f &&
               v->getElasticityDamping()==.003f && v->getMaterialModel()==PxDeformableVolumeMaterialModel::eCO_ROTATIONAL &&
               s->getYoungsModulus()==10000.f+i && s->getPoissons()==.27f && s->getDynamicFriction()==.5f &&
               s->getElasticityDamping()==.006f && s->getThickness()==.04f &&
               s->getBendingStiffness()==15.f && s->getBendingDamping()==.015f;
    };
    auto advance=[](PxScene& scene) {
        PxU32 error=0;
        return scene.simulate(1.f/60.f) && scene.fetchResults(true,&error) && !error;
    };
    auto verify=[&]() {
        for(PxU32 i=0;i<count;++i)
        {
            if(!create(i)) return false;
            if(i==7 && !(scenes[0]=createScene())) return false;
        }
        scenes[1]=createScene();
        if(!scenes[1] || physics.getNbDeformableVolumeMaterials()!=count ||
           physics.getNbDeformableSurfaceMaterials()!=count) return false;
        PxDeformableVolumeMaterial* vp[8]={};
        PxDeformableSurfaceMaterial* sp[8]={};
        if(physics.getDeformableVolumeMaterials(vp,8,count-4)!=4 ||
           physics.getDeformableSurfaceMaterials(sp,8,count-4)!=4) return false;
        for(PxU32 i=0;i<4;++i) if(vp[i]!=volume[count-4+i] || sp[i]!=surface[count-4+i]) return false;
        if(!advance(*scenes[0]) || !advance(*scenes[1])) return false;
        for(PxU32 i=0;i<count;++i)
        {
            auto* v=volume[i];
            auto* s=surface[i];
            v->acquireReference();
            s->acquireReference();
            const bool retained=v->getReferenceCount()==2 && s->getReferenceCount()==2;
            s->release();
            v->release();
            if(!retained) return false;
            v->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
            s->setThickness(.2f);
            s->setBendingDamping(.08f);
            s->setBendingStiffness(17.f);
            for(PxDeformableMaterial* p:{static_cast<PxDeformableMaterial*>(v),static_cast<PxDeformableMaterial*>(s)})
            {
                p->setYoungsModulus(40000.f+i);
                p->setPoissons(.36f);
                p->setElasticityDamping(.005f);
                p->setDynamicFriction(.1f);
                if(p->getYoungsModulus()!=40000.f+i || p->getPoissons()!=.36f ||
                   p->getElasticityDamping()!=.005f || p->getDynamicFriction()!=.1f) return false;
            }
            if(v->getMaterialModel()!=PxDeformableVolumeMaterialModel::eNEO_HOOKEAN ||
               s->getThickness()!=.2f || s->getBendingDamping()!=.08f || s->getBendingStiffness()!=17.f) return false;
        }
        if(!advance(*scenes[0])) return false;
        for(PxU32 i=0;i<count;i+=2)
        {
            volume[i]->release();
            surface[i]->release();
            if(!create(i)) return false;
        }
        return physics.getNbDeformableVolumeMaterials()==count &&
               physics.getNbDeformableSurfaceMaterials()==count && advance(*scenes[1]) && advance(*scenes[0]);
    };
    bool ok=verify();
    for(auto* p:volume) if(p) p->release();
    for(auto* p:surface) if(p) p->release();
    for(auto* scene:scenes) if(scene)
    {
        if(ok) ok=advance(*scene);
        scene->release();
    }
    ok=ok && !physics.getNbDeformableVolumeMaterials() && !physics.getNbDeformableSurfaceMaterials();
    if(ok) std::puts("Public FEM materials: 257 volumes, 257 surfaces, 2 GPU scenes, updates, reuse and release passed");
    return ok;
}
