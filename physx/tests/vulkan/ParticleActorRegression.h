// SPDX-License-Identifier: Apache-2.0
// Only command upload and readback use the fixture. The SDK owns the solve.
struct ParticleActors
{
    ParticleSceneMaterials::Dispatcher dispatch;
    vk::Context& ctx;
    vk::ParticlePredict io;
    vk::Buffer host;
    PxScene* scenes[2]={};
    PxPBDParticleSystem* actors[2]={};
    PxVulkanParticleBuffer* buffers[2]={};
    PxPBDMaterial* material=nullptr;
    explicit ParticleActors(vk::Context& c):ctx(c),io(c) {}
    ~ParticleActors()
    {
        for(auto* a:actors) if(a) a->release();
        for(auto* b:buffers) if(b) b->release();
        for(auto* s:scenes) if(s) s->release();
        if(material) material->release();
        host.destroy(ctx.device);
    }
    static bool fail(int line) { std::printf("Particle actor failure at %d\n",line); return false; }
    bool reset()
    {
        if(!io.begin()) return false;
        for(U i=0;i<2;++i)
        {
            const auto v=buffers[i]->getVulkanViews();
            const V p={16.f*i,0,0,1},speed={4,0,0,0};
            vkCmdUpdateBuffer(io.cmd,v.positionInvMass,0,16,&p);
            vkCmdUpdateBuffer(io.cmd,v.velocity,0,16,&speed);
            vkCmdUpdateBuffer(io.cmd,v.phase,0,4,&i);
            buffers[i]->raiseFlags(PxParticleBufferFlag::eALL);
        }
        return io.finish();
    }
    bool check(U i,float x,float y,float speed)
    {
        if(!io.begin()) return false;
        const auto v=buffers[i]->getVulkanViews();
        const VkBufferCopy p={0,0,16},vel={0,16,16};
        vkCmdCopyBuffer(io.cmd,v.positionInvMass,host.handle,1,&p);
        vkCmdCopyBuffer(io.cmd,v.velocity,host.handle,1,&vel);
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(io.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        if(!io.finish()) return false;
        const auto* data=static_cast<const V*>(host.mapped);
        if(data[0].x==x && data[0].y==y && data[1].x==speed) return true;
        std::printf("Actor %u pos %g %g vx %g expected %g %g %g\n",i,data[0].x,data[0].y,data[1].x,x,y,speed);
        return false;
    }
    bool run()
    {
        auto& sdk=PxGetPhysics();
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.cpuDispatcher=&dispatch;
        desc.filterShader=ParticleSceneMaterials::filter;
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
        desc.broadPhaseType=PxBroadPhaseType::eGPU;
        desc.solverType=PxSolverType::ePGS;
        scenes[0]=PxCreateVulkanScene(sdk,desc,ctx);
        desc.solverType=PxSolverType::eTGS;
        desc.gravity=PxVec3(0,-8,0);
        desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
        scenes[1]=PxCreateVulkanScene(sdk,desc,ctx);
        material=sdk.createPBDMaterial(0,.25f,0,0,0,0,0,0,0);
        if(!scenes[0] || !scenes[1] || !material || !host.create(ctx,32,true) || !io.init()) return fail(__LINE__);
        auto& a=*scenes[0];
        auto& b=*scenes[1];
        for(U i=0;i<2;++i)
        {
            auto* actor=actors[i]=PxCreateVulkanPBDParticleSystem(sdk,ctx);
            buffers[i]=PxCreateVulkanParticleBuffer(sdk,4,ctx);
            if(!actor || !buffers[i] || actor->getScene() || actor->getCudaContextManager() ||
               actor->getType()!=PxActorType::ePBD_PARTICLESYSTEM || actor->getGridSizeX()!=128 ||
               actor->getContactOffset()!=.1f+.001f) return fail(__LINE__);
            actor->setGridSizeX(16);
            actor->setGridSizeY(16);
            actor->setGridSizeZ(16);
            actor->setSolverIterationCounts(i?8:2,i?0:3);
            actor->setContactOffset(.125f);
            actor->setName("vulkan actor");
            if(!a.addActor(*actor) || actor->getScene()!=&a || std::strcmp(actor->getName(),"vulkan actor")) return fail(__LINE__);
            if(actor->createPhase(material,{}) || actor->createPhase(material,{})!=1) return fail(__LINE__);
            PxParticleMaterial* m=nullptr;
            if(actor->getNbParticleMaterials()!=1 || actor->getParticleMaterials(&m,1)!=1 || m!=material) return fail(__LINE__);
            buffers[i]->setNbActiveParticles(1);
            actor->addParticleBuffer(buffers[i]);
        }
        auto& errors=static_cast<Errors&>(PxGetFoundation().getErrorCallback());
        errors.expected="unbound buffer";
        actors[1]->addParticleBuffer(buffers[0]);
        if(errors.expected) return fail(__LINE__);
        auto* diffuse=PxCreateVulkanParticleAndDiffuseBuffer(sdk,4,8,ctx);
        if(!diffuse) return fail(__LINE__);
        actors[1]->addParticleBuffer(diffuse);
        errors.expected="unsupported diffuse generation";
        const bool rejected=!a.simulate(1) && !errors.expected;
        diffuse->release();
        if(!rejected) return fail(__LINE__);
        U error=0;
        PxPBDParticleSystem* found[2]={};
        if(a.getNbPBDParticleSystems()!=2 || a.getPBDParticleSystems(found,2)!=2 || found[0]==found[1] ||
           !reset() || !a.simulate(1)) return fail(__LINE__);
        errors.expected="belongs to a running scene";
        buffers[1]->setNbActiveParticles(0);
        if(errors.expected || buffers[1]->getNbActiveParticles()!=1 ||
           !a.fetchResults(true,&error) || error) return fail(__LINE__);
        for(U i=0;i<2;++i)
        {
            const auto box=actors[i]->getWorldBounds(1);
            if(!check(i,16.f*i+3,0,3) || box.isEmpty() || box.getCenter().x!=16.f*i+3 ||
               box.getExtents().x!=.125f) return fail(__LINE__);
        }
        material->setDamping(0);
        if(!a.collide(1) || !a.fetchCollision(true) || !a.advance() || !a.fetchResults(true,&error) ||
           error || !check(0,6,0,3)) return fail(__LINE__);
        for(auto* actor:actors)
        {
            a.removeActor(*actor);
            if(actor->getScene() || !b.addActor(*actor)) return fail(__LINE__);
        }
        if(a.getNbPBDParticleSystems() || b.getNbPBDParticleSystems()!=2 || !reset() ||
           !b.simulate(1) || !b.fetchResults(true,&error) || error ||
           !check(0,4,-4.5f,4) || !check(1,20,-4.5f,4)) return fail(__LINE__);
        // Force a device-side phase failure in the second system. Neither
        // user buffer may advance, and the scene must report corruption.
        const U invalid=100;
        if(!io.begin()) return fail(__LINE__);
        vkCmdUpdateBuffer(io.cmd,buffers[1]->getVulkanViews().phase,0,4,&invalid);
        if(!io.finish()) return fail(__LINE__);
        buffers[1]->raiseFlags(PxParticleBufferFlag::eUPDATE_PHASE);
        errors.expectedCode=PxErrorCode::eINTERNAL_ERROR;
        errors.expected="particle solve";
        if(!b.simulate(1) || !b.fetchResults(true,&error) || error!=U(PxErrorCode::eINTERNAL_ERROR) ||
           errors.expected || !check(0,4,-4.5f,4) || !check(1,20,-4.5f,4)) return fail(__LINE__);
        errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
        actors[0]->release();
        actors[0]=nullptr;
        if(b.getNbPBDParticleSystems()!=1) return fail(__LINE__);
        actors[1]->removeParticleBuffer(buffers[1]);
        actors[1]->addParticleBuffer(buffers[0]);
        buffers[0]->release();
        buffers[0]=nullptr;
        scenes[1]->release();
        scenes[1]=nullptr;
        if(actors[1]->getScene()) return fail(__LINE__);
        std::puts("Particle actors: PxScene PGS, split advance, TGS shared iterations, bounds, migration, guards, GPU rollback and release passed");
        return true;
    }
};
