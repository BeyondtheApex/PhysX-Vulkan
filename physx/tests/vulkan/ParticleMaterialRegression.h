// SPDX-License-Identifier: Apache-2.0
// Exercise the SDK table both before and after creation of two independent
// GPU scenes. Reuse released handles with events pending on one scene.
static bool testPBDMaterials(PxPhysics& physics,DeviceContext& context)
{
    if(physics.getNbPBDMaterials()) return false;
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
    auto create=[&]() {
        return physics.createPBDMaterial(.15f,.25f,.35f,.45f,.55f,.65f,.75f,0,0,.85f,.95f);
    };
    constexpr PxU32 count=257;
    PxPBDMaterial* materials[count]={};
    PxScene* scenes[2]={};
    auto advance=[](PxScene& scene) {
        PxU32 error=0;
        return scene.simulate(1.f/60.f) && scene.fetchResults(true,&error) && !error;
    };
    auto verify=[&]() {
        for(PxU32 i=0;i<count;++i)
        {
            auto* p=materials[i]=create();
            if(!p || p->getConcreteType()!=PxConcreteType::ePBD_MATERIAL || p->getReferenceCount()!=1 ||
               p->getFriction()!=.15f || p->getDamping()!=.25f || p->getAdhesion()!=.35f ||
               p->getViscosity()!=.45f || p->getVorticityConfinement()!=.55f || p->getSurfaceTension()!=.65f ||
               p->getCohesion()!=.75f || p->getCFLCoefficient()!=.85f || p->getGravityScale()!=.95f ||
               p->getParticleFrictionScale()!=1.f || p->getParticleAdhesionScale()!=1.f) return false;
            if(i==7 && !(scenes[0]=createScene())) return false;
        }
        scenes[1]=createScene();
        if(!scenes[1] || physics.getNbPBDMaterials()!=count) return false;
        PxPBDMaterial* page[8]={};
        if(physics.getPBDMaterials(page,8,count-4)!=4 || physics.getPBDMaterials(page,8,count)!=0) return false;
        for(PxU32 i=0;i<4;++i) if(page[i]!=materials[count-4+i]) return false;
        if(!advance(*scenes[0]) || !advance(*scenes[1])) return false;
        for(PxU32 i=0;i<count;++i)
        {
            auto* p=materials[i];
            p->acquireReference();
            if(p->getReferenceCount()!=2) return false;
            p->release();
            p->setFriction(.41f);
            p->setDamping(.42f);
            p->setAdhesion(.43f);
            p->setViscosity(.44f);
            p->setVorticityConfinement(.45f);
            p->setSurfaceTension(.46f);
            p->setCohesion(.47f);
            p->setCFLCoefficient(.48f);
            p->setGravityScale(-.49f);
            p->setAdhesionRadiusScale(1.5f);
            p->setParticleFrictionScale(.51f);
            p->setParticleAdhesionScale(.52f);
            if(p->getFriction()!=.41f || p->getDamping()!=.42f || p->getAdhesion()!=.43f ||
               p->getViscosity()!=.44f || p->getVorticityConfinement()!=.45f || p->getSurfaceTension()!=.46f ||
               p->getCohesion()!=.47f || p->getCFLCoefficient()!=.48f || p->getGravityScale()!=-.49f ||
               p->getAdhesionRadiusScale()!=1.5f || p->getParticleFrictionScale()!=.51f ||
               p->getParticleAdhesionScale()!=.52f || p->getReferenceCount()!=1) return false;
        }
        if(!advance(*scenes[0])) return false;
        for(PxU32 i=0;i<count;i+=2)
        {
            materials[i]->release();
            if(!(materials[i]=create())) return false;
        }
        return physics.getNbPBDMaterials()==count && advance(*scenes[1]) && advance(*scenes[0]);
    };
    bool ok=verify();
    for(auto* p:materials) if(p) p->release();
    for(auto* scene:scenes) if(scene)
    {
        if(ok) ok=advance(*scene);
        scene->release();
    }
    ok=ok && !physics.getNbPBDMaterials();
    if(ok) std::puts("Public PBD materials: 257 entries, 2 GPU scenes, updates, reuse and release passed");
    return ok;
}
