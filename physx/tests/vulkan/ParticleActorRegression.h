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
    struct Events final : PxVulkanParticleSystemCallback
    {
        using View=PxVulkanParticleSystemViews;
        VkBuffer staging=VK_NULL_HANDLE;
        PxPBDParticleSystem* first=nullptr;
        U frame=0,begins=0,advances=0,posts=0;
        bool onBegin(const View& v,VkCommandBuffer cmd) override
        {
            if(v.gpuIndex!=(v.system==first?0u:1u) || advances || posts || !v.hasState || v.nbParticles!=(frame>=4?0u:1u)) return false;
            ++begins;
            if(v.system!=first) return true;
            if(frame==1)
            {
                // The next gather grows both scratch allocations.
                if(v.maxParticles!=4) return false;
                auto read=[&](PxVulkanParticleRange r,VkDeviceSize offset) {
                    VkBufferCopy region={r.offset,offset,4};
                    vkCmdCopyBuffer(cmd,r.buffer,staging,1,&region);
                };
                read(v.sortedPositionInvMass,0);
                read(v.neighborCount,4);
            }
            if(frame==2)
            {
                const float x=32;
                vkCmdUpdateBuffer(cmd,v.positionInvMass.buffer,v.positionInvMass.offset,4,&x);
            }
            return true;
        }
        bool onAdvance(const View& v,VkCommandBuffer cmd) override
        {
            if(begins!=2 || posts || v.nbParticles!=1) return false;
            ++advances;
            if(frame==1)
            {
                if(v.maxParticles!=(v.system==first?12u:4u)) return false;
                const float x=10,speed=7;
                vkCmdUpdateBuffer(cmd,v.sortedPositionInvMass.buffer,v.sortedPositionInvMass.offset,4,&x);
                vkCmdUpdateBuffer(cmd,v.sortedVelocity.buffer,v.sortedVelocity.offset,4,&speed);
            }
            return true;
        }
        bool onPostSolve(const View& v,VkCommandBuffer) override
        {
            ++posts;
            return frame!=5 && begins==2 && advances==(frame>=3?0u:2u) &&
                   v.nbParticles==(frame>=3?0u:1u) && (frame<3 || !v.nbParticleBuffers);
        }
    } events;

    struct Observer final : PxVulkanParticleSystemCallback
    {
        using View=PxVulkanParticleSystemViews;
        Events* previous=nullptr;
        U begins=0,advances=0,posts=0;
        bool onBegin(const View&,VkCommandBuffer) override { return previous->begins==++begins; }
        bool onAdvance(const View& v,VkCommandBuffer cmd) override
        {
            if(previous->frame==1 && v.system==previous->first)
            {
                // Observe the earlier callback's transfer write before integration.
                VkBufferCopy region={v.sortedVelocity.offset,8,4};
                vkCmdCopyBuffer(cmd,v.sortedVelocity.buffer,previous->staging,1,&region);
            }
            return previous->advances==++advances;
        }
        bool onPostSolve(const View&,VkCommandBuffer) override { return previous->posts==++posts; }
    } observer;
    PxVulkanMultiCallback chain,nested;

    bool callbacks(PxScene& scene)
    {
        auto& errors=static_cast<Errors&>(PxGetFoundation().getErrorCallback());
        events.staging=host.handle;
        events.first=actors[0];
        observer.previous=&events;
        if(chain.addCallback(nullptr) || chain.addCallback(&chain) || !chain.addCallback(&events) ||
           chain.addCallback(&events) || !chain.addCallback(&nested) || nested.addCallback(&chain) ||
           !nested.addCallback(&observer)) return fail(__LINE__);
        for(auto* actor:actors) if(!PxSetVulkanParticleSystemCallback(*actor,&chain)) return fail(__LINE__);
        auto* extra=PxCreateVulkanParticleBuffer(PxGetPhysics(),8,ctx);
        if(!extra) return fail(__LINE__);
        actors[0]->addParticleBuffer(extra);
        auto tick=[&](U frame) {
            observer.begins=observer.advances=observer.posts=0;
            events.frame=frame;
            events.begins=events.advances=events.posts=0;
            U error=0;
            if(!scene.simulate(1)) return false;
            if(frame==1)
            {
                errors.expected="running Vulkan particle callback";
                if(PxSetVulkanParticleSystemCallback(*actors[0],nullptr) || errors.expected) return false;
            }
            if(!scene.fetchResults(true,&error)) return false;
            if(frame==5) return error==U(PxErrorCode::eINTERNAL_ERROR) && events.posts==1 && observer.posts==0;
            return !error && events.posts==2 && observer.posts==2;
        };
        const bool ok=tick(1);
        const auto* read=static_cast<const float*>(host.mapped);
        if(!ok || read[0]!=6 || read[1]!=0 || read[2]!=7 || !check(0,10,0,7) || !check(1,10,0,7) ||
           !tick(2) || !check(0,39,0,7) || !check(1,17,0,7))
        {
            extra->release();
            return fail(__LINE__);
        }
        extra->release();
        for(U i=0;i<2;++i) actors[i]->removeParticleBuffer(buffers[i]);
        if(!tick(3) || !tick(4)) return fail(__LINE__);
        for(U i=0;i<2;++i) actors[i]->addParticleBuffer(buffers[i]);
        errors.expectedCode=PxErrorCode::eINTERNAL_ERROR;
        errors.expected="particle solve";
        if(!tick(5) || errors.expected || !check(0,39,0,7) || !check(1,17,0,7)) return fail(__LINE__);
        errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
        for(auto* actor:actors) if(!PxSetVulkanParticleSystemCallback(*actor,nullptr)) return fail(__LINE__);
        if(!chain.removeCallback(&nested) || chain.removeCallback(&nested) || !nested.removeCallback(&observer) ||
           !chain.removeCallback(&events)) return fail(__LINE__);
        std::puts("Particle callbacks: nested order, previous state, growth, GPU writes, cross-system order, empty scene and cancellation passed");
        return true;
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
        {
            // A regular buffer precedes both diffuse sources. The second source
            // spans many tiles and must not move when the first is resized.
            DiffuseFixture first(io),second(io);
            auto& actor=*actors[1];
            const U phase=actor.createPhase(material,PxParticlePhaseFlags(PxParticlePhaseFlag::eParticlePhaseFluid)|
                                           PxParticlePhaseFlag::eParticlePhaseSelfCollide);
            actor.setParticleFlag(PxParticleFlag::eFULL_DIFFUSE_ADVECTION,true);
            if(!reset() || !first.init(actor,phase,32,128,100) || !second.init(actor,phase,1001,2307,200))
                return fail(__LINE__);
            const U limits[]={128,128,128,45,45,0,0,128,128};
            const U counts[]={32,64,96,45,45,0,0,32,64};
            for(U frame=0;frame<9;++frame)
            {
                first.user->setMaxActiveDiffuseParticles(limits[frame]);
                U fault=0;
                if(!a.simulate(1.f/64) || !a.fetchResults(true,&fault) || fault) return fail(__LINE__);
                a.fetchResultsParticleSystem();
                if(first.user->getFlatListStartIndex()!=1 || second.user->getFlatListStartIndex()!=33 ||
                   !first.check(counts[frame]) || !second.check(PxMin(2307u,1001*(frame+1)))) return fail(__LINE__);
            }
            actor.setParticleFlag(PxParticleFlag::eFULL_DIFFUSE_ADVECTION,false);
            std::puts("Diffuse buffers: 96 to 45, zero, restart, 2307 limit, multi-tile writes and protected tails passed");
        }
        {
            // More than 128 tiles per slice forces each scan lane to prefix
            // multiple blocks. Every third particle is a non-emitting solid.
            constexpr U sources=16643,live=sources-sources/3;
            DiffuseFixture large(io);
            auto& actor=*actors[0];
            const U phase=actor.createPhase(material,PxParticlePhaseFlag::eParticlePhaseFluid);
            U fault=0;
            if(!large.init(actor,phase,sources,live+19,512,true) ||
               !a.simulate(1.f/64) || !a.fetchResults(true,&fault) || fault || !large.check(live))
                return fail(__LINE__);
            for(U i=0;i<live;++i)
            {
                const U source=i+(i/2);
                const V& v=large.last[i];
                if(std::fabs(v.x-512.f-float(source%32))>.1f ||
                   std::fabs(v.z-float(source/32))>.03f) return fail(__LINE__);
            }
            std::puts("Diffuse prefix: 16643 sources, 11096 ordered births, sparse phase mask and tail passed");
        }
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
           error || !check(0,6,0,3) || !callbacks(a)) return fail(__LINE__);
        for(auto* actor:actors)
        {
            a.removeActor(*actor);
            if(actor->getScene() || !b.addActor(*actor)) return fail(__LINE__);
        }
        DiffuseFixture retained(io);
        const U fluid=actors[0]->createPhase(material,PxParticlePhaseFlag::eParticlePhaseFluid);
        if(!retained.init(*actors[0],fluid,65,257,300)) return fail(__LINE__);
        if(a.getNbPBDParticleSystems() || b.getNbPBDParticleSystems()!=2 || !reset() ||
           !b.simulate(1) || !b.fetchResults(true,&error) || error ||
           !check(0,4,-4.5f,4) || !check(1,20,-4.5f,4)) return fail(__LINE__);
        if(!retained.check(65,false,true)) return fail(__LINE__);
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
        if(!retained.check(65,true,true)) return fail(__LINE__);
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
        // Force a late diffuse GPU arithmetic fault after both buffers have
        // been populated. No ordinary or diffuse data may advance.
        {
            PxScene* faultScene=PxCreateVulkanScene(sdk,desc,ctx);
            if(!faultScene) return fail(__LINE__);
            DiffuseFixture healthy(io),faulty(io);
            auto testFault=[&]() {
                auto& actor=*actors[1];
                if(!faultScene->addActor(actor)) return false;
                const U faultPhase=actor.createPhase(material,PxParticlePhaseFlag::eParticlePhaseFluid);
                if(!healthy.init(actor,faultPhase,33,128,100) ||
                   !faulty.init(actor,faultPhase,64,256,300)) return false;
                if(!faultScene->simulate(.125f) || !faultScene->fetchResults(true,&error) || error ||
                   !healthy.check(33,false,true) || !faulty.check(64,false,true)) return false;
                auto params=faulty.user->getDiffuseParticleParams();
                params.kineticEnergyWeight=PX_MAX_F32;
                faulty.user->setDiffuseParticleParams(params);
                errors.expectedCode=PxErrorCode::eINTERNAL_ERROR;
                errors.expected="particle solve";
                const bool result=faultScene->simulate(.125f) && faultScene->fetchResults(true,&error) &&
                    error==U(PxErrorCode::eINTERNAL_ERROR) && !errors.expected &&
                    healthy.check(33,true,true) && faulty.check(64,true,true);
                errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
                return result;
            };
            const bool ok=testFault();
            faultScene->release();
            if(!ok) return fail(__LINE__);
        }
        std::puts("Diffuse rollback: cross-system phase failure and late generation overflow passed");
        std::puts("Particle actors: PxScene PGS, split advance, TGS shared iterations, bounds, migration, guards, GPU rollback and release passed");
        return true;
    }
};
