// SPDX-License-Identifier: Apache-2.0
struct ParticleSceneMaterials
{
    struct Dispatcher : PxCpuDispatcher
    {
        void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
        U getWorkerCount() const override { return 0; }
    } dispatcher;
    vk::Context& ctx;
    vk::ParticlePredict owner;
    vk::ParticleBindings system;
    vk::ParticleMaterials table;
    vk::ParticleCalibration calibration;
    PxScene* scenes[2]={};
    PxPBDMaterial* materials[257]={};
    PxVulkanParticleBuffer* user=nullptr;
    vk::Buffer host;
    U phase=0;

    explicit ParticleSceneMaterials(vk::Context& context):ctx(context),owner(context),system(context) {}
    ~ParticleSceneMaterials()
    {
        if(user) user->release();
        for(auto* scene:scenes) if(scene) scene->release();
        for(auto* material:materials) if(material) material->release();
        host.destroy(ctx.device);
    }
    static PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                                PxPairFlags& flags,const void*,U)
    {
        flags=PxPairFlag::eCONTACT_DEFAULT;
        return PxFilterFlag::eDEFAULT;
    }
    static bool advance(PxScene& scene)
    {
        U error=0;
        return scene.simulate(1.f/60.f) && scene.fetchResults(true,&error) && !error;
    }
    bool check(PxScene& scene,float damping)
    {
        vk::ParticleStep step={};
        step.grid.capacity=1;
        vk::ParticleParameters p;
        p.x=p.y=p.z=16;
        if(!calibration.configure(step,p,1.f,4,1,false,false) || !table.snapshot(scene,ctx,step)) return false;
        if(step.grid.groups!=3 || step.groups[0]!=step.groups[2] || step.groups[0]==step.groups[1] ||
           step.grid.materialStride!=15 || step.grid.materials<257) return false;
        const U* records=static_cast<const U*>(step.materials);
        for(U i=0;i<step.grid.materials;++i)
        {
            const U* v=records+15*i;
            if(i!=step.groups[0] && i!=step.groups[1])
            {
                for(U j=0;j<15;++j) if(v[j]) return false;
                continue;
            }
            const U expected[]={word(.15f),word(i==step.groups[0]?damping:.25f),word(.35f),word(.95f),0,0,
                word(.45f),word(.55f),word(.65f),word(.75f),0,0,word(.85f),word(1.f),word(1.f)};
            if(std::memcmp(v,expected,sizeof(expected))) return false;
        }
        const auto view=user->getVulkanViews();
        if(!owner.begin()) return false;
        const V pos={0,0,0,1},vel={4,0,0,0};
        vkCmdUpdateBuffer(owner.cmd,view.positionInvMass,0,16,&pos);
        vkCmdUpdateBuffer(owner.cmd,view.velocity,0,16,&vel);
        vkCmdUpdateBuffer(owner.cmd,view.phase,0,4,&phase);
        user->raiseFlags(PxParticleBufferFlag::eALL);
        if(!system.recordMain(owner.cmd,step)) return false;
        const VkBufferCopy a={0,0,16},b={0,16,16};
        vkCmdCopyBuffer(owner.cmd,view.positionInvMass,host.handle,1,&a);
        vkCmdCopyBuffer(owner.cmd,view.velocity,host.handle,1,&b);
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(owner.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        U error=0;
        if(!system.complete(owner.finish(),error)) return false;
        const auto* states=static_cast<const V*>(host.mapped);
        const float speed=4.f*(1.f-damping);
        return states[0].x==speed && states[1].x==speed;
    }
    bool run()
    {
        auto& physics=PxGetPhysics();
        PxSceneDesc desc(physics.getTolerancesScale());
        desc.cpuDispatcher=&dispatcher;
        desc.filterShader=filter;
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
        desc.broadPhaseType=PxBroadPhaseType::eGPU;
        for(auto& s:scenes) if(!(s=PxCreateVulkanScene(physics,desc,ctx))) return false;
        for(auto& m:materials)
            if(!(m=physics.createPBDMaterial(.15f,.25f,.35f,.45f,.55f,.65f,.75f,0,0,.85f,.95f))) return false;
        user=PxCreateVulkanParticleBuffer(physics,1,ctx);
        if(!user || !owner.init() || !host.create(ctx,32,true) || !system.add(*user)) return false;
        user->setNbActiveParticles(1);
        U second=0;
        const auto self=PxParticlePhaseFlag::eParticlePhaseSelfCollide;
        if(!table.createPhase(*materials[256],self,phase) || phase!=U(self) ||
           !table.createPhase(*materials[0],PxParticlePhaseFlags(),second) || second!=1 ||
           !table.createPhase(*materials[256],self,phase) || phase!=(2u|U(self))) return false;
        auto& a=*scenes[0];
        auto& b=*scenes[1];
        vk::ParticleStep step={};
        if(table.snapshot(a,ctx,step) || !advance(a) || !advance(b) || !check(a,.25f) || !check(b,.25f)) return false;
        materials[256]->setDamping(.75f);
        if(!check(a,.25f) || !advance(a) || !check(a,.75f) || !check(b,.25f) ||
           !advance(b) || !check(b,.75f)) return false;
        materials[256]->release();
        materials[256]=nullptr;
        if(!advance(a) || table.snapshot(a,ctx,step) || !check(b,.75f) ||
           !advance(b) || table.snapshot(b,ctx,step)) return false;
        std::puts("Particle scene materials: 2 scene snapshots, 257 handles, alias phases, damping and removal passed");
        return true;
    }
};
