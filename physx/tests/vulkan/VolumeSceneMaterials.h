// SPDX-License-Identifier: Apache-2.0
struct VolumeSceneMaterials
{
    using Table=vk::DeformableMaterials;
    ParticleSceneMaterials::Dispatcher dispatcher;
    PxScene* scenes[2]={};
    PxDeformableVolumeMaterial* volume=nullptr;
    PxDeformableSurfaceMaterial* surface=nullptr;
    Table::Volume initial={},latest={};
    ~VolumeSceneMaterials()
    {
        if(volume) volume->release();
        if(surface) surface->release();
        for(auto* s:scenes) if(s) s->release();
    }
    bool run(PxPhysics& sdk,vk::Context& ctx)
    {
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.cpuDispatcher=&dispatcher;
        desc.filterShader=ParticleSceneMaterials::filter;
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
        desc.broadPhaseType=PxBroadPhaseType::eGPU;
        for(auto& s:scenes) if(!(s=PxCreateVulkanScene(sdk,desc,ctx))) return false;
        volume=sdk.createDeformableVolumeMaterial(11000.f,.16f,.45f,.003f);
        surface=sdk.createDeformableSurfaceMaterial(13000.f,.24f,.31f,.05f,13.f,.004f,.06f);
        if(!volume || !surface) return false;
        volume->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
        auto read=[&](PxScene& scene,bool updated) {
            Table::Volume v={};
            Table::Surface s={};
            if(!Table::snapshot(scene,ctx,*volume,v) || !Table::snapshot(scene,ctx,*surface,s)) return false;
            if(v.friction!=.45f || s.young!=13000.f || s.poisson!=.24f || s.friction!=.31f ||
               s.bendingStiffness!=13.f || s.damping!=.004f || s.bendingDamping!=.06f) return false;
            if(updated)
            {
                latest=v;
                return v.young==200000.f && v.poisson==.3f && v.damping==0 && v.model==0 && s.thickness==.2f;
            }
            initial=v;
            return v.young==11000.f && v.poisson==.16f && v.damping==.003f && v.model==1 && s.thickness==.05f;
        };
        for(auto* s:scenes) if(!ParticleSceneMaterials::advance(*s) || !read(*s,false)) return false;
        volume->setMaterialModel(PxDeformableVolumeMaterialModel::eCO_ROTATIONAL);
        volume->setYoungsModulus(200000.f);
        volume->setPoissons(.3f);
        volume->setElasticityDamping(0);
        surface->setThickness(.2f);
        if(!ParticleSceneMaterials::advance(*scenes[0]) || !read(*scenes[0],true) || !read(*scenes[1],false) ||
           !ParticleSceneMaterials::advance(*scenes[1]) || !read(*scenes[1],true)) return false;
        std::puts("FEM scene materials: independent volume and surface snapshots passed");
        return true;
    }
};
