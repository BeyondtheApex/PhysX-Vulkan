// SPDX-License-Identifier: Apache-2.0
// Two particle systems and two registered rigid leaves. Prediction,
// speculative volumes, pair transitions and both particle solves share a
// single command buffer and one error word, with no intermediate host read.
struct ParticlePairs
{
    vk::Context& ctx;
    vk::ParticlePredict owner;
    vk::ParticleBindings left,right;
    vk::ParticleBatch batch;
    PxVulkanParticleBuffer* users[2]={};
    vk::Buffer cache,shared,readback;
    Bp::BroadPhase* bp=nullptr;
    static constexpr U leaves=4;
    Case data{1,0};
    vk::ParticleStep step={};
    vk::ParticleCalibration calibration;
    vk::ParticleParameters settings;

    explicit ParticlePairs(vk::Context& c):ctx(c),owner(c),left(c),right(c) {}
    ~ParticlePairs()
    {
        if(bp) bp->release();
        for(auto* b:users) if(b) b->release();
        for(auto* b:{&cache,&shared,&readback}) b->destroy(ctx.device);
    }
    bool failure(int line)
    {
        std::printf("Particle BP rejected at %d\n",line);
        return false;
    }
    bool init()
    {
        PxBroadPhaseDesc desc(PxBroadPhaseType::eGPU);
        desc.mFoundLostPairsCapacity=1;
        bp=vk::createBroadPhase(desc,ctx);
        if(!bp || !owner.init() || !cache.create(ctx,64*leaves,true) ||
           !shared.create(ctx,4,true) || !readback.create(ctx,64,true)) return failure(__LINE__);
        std::memset(cache.mapped,0,64*leaves);
        PxBounds3 initial[leaves];
        U indices[leaves]={0,1,2,3},env[leaves]={};
        float distances[leaves]={0,.125f,0,.125f};
        Bp::FilterGroup::Enum filterGroups[leaves];
        for(U i=0;i<leaves;++i)
        {
            const float x=i==0?0.f:i==1?-10.f:i==2?10.f:20.f;
            filterGroups[i]=i%2?Bp::FilterGroup::Enum(((i+1)<<3)|Bp::FilterType::PARTICLESYSTEM)
                               :Bp::getFilterGroup_Dynamics(i,false);
            initial[i]=PxBounds3::centerExtents(PxVec3(x,0,0),PxVec3(.25f));
        }
        Bp::BpFilter filter(false,false);
        Bp::BroadPhaseUpdateData add(indices,leaves,nullptr,0,nullptr,0,initial,filterGroups,distances,env,leaves,filter,false,false);
        bp->update(nullptr,add,nullptr);
        U count=0;
        bp->getCreatedPairs(count);
        if(count || vk::hasBroadPhaseError(*bp)) return failure(__LINE__);
        step.grid={1,groups,materials,stride,0,0,0,0,0,0,0,0,0};
        // Group zero uses the fixture's undamped material, so the
        // analytic endpoint is exactly x+speed for this unit-time step.
        data.meta[2]=0;
        step.groups=data.meta.data()+2;
        step.materials=step.groups+groups;
        settings.maxNeighbors=8;
        settings.x=settings.y=settings.z=8;
        settings.shapeContactDistance=.125f;
        for(auto& user:users)
        {
            user=PxCreateVulkanParticleBuffer(PxGetPhysics(),1,ctx);
            if(!user) return failure(__LINE__);
            user->setNbActiveParticles(1);
        }
        return left.add(*users[0]) && right.add(*users[1]);
    }

    bool frame(float x,float speed,float y,bool ccd,bool tgs,U expected,U add,U drop,bool corrupt=false,bool late=false)
    {
        settings.speculative=ccd;
        if(!calibration.configure(step,settings,1.f,4,1,tgs,false) || !owner.begin()) return failure(__LINE__);
        const auto cmd=owner.cmd;
        vkCmdFillBuffer(cmd,shared.handle,0,4,0);
        V pos[2]={{x,0,0,1},{y,0,0,1}},vel[2]={{speed,0,0,0},{0,0,0,0}};

        const vk::Buffer* before[]={left.committedBounds(),right.committedBounds()};
        for(U i=0;i<2;++i)
        {
            const auto view=users[i]->getVulkanViews();
            const U phase=corrupt && i==1?groups:0;
            vkCmdUpdateBuffer(cmd,view.positionInvMass,0,16,pos+i);
            vkCmdUpdateBuffer(cmd,view.velocity,0,16,vel+i);
            vkCmdUpdateBuffer(cmd,view.phase,0,4,&phase);
            users[i]->raiseFlags(PxParticleBufferFlag::eALL);
        }
        auto otherStep=step;
        std::vector<U> materialsCopy(step.groups+groups,step.groups+groups+materials*stride);
        if(late)
        {
            // Fails inside density derivation, after both leaf queries and
            // the entire left solve have already run on the device.
            materialsCopy[8]=word(INFINITY);
            otherStep.materials=materialsCopy.data();
        }
        vk::ParticleBatch::Entry entries[]={{left,step,1},{right,otherStep,3}};
        if(!batch.record(cmd,*bp,cache,leaves,shared,entries,2)) return failure(__LINE__);
        for(U i=0;i<2;++i)
        {
            const auto view=users[i]->getVulkanViews();
            const VkBufferCopy p={0,16ull*i,16},v={0,32ull+16ull*i,16};
            vkCmdCopyBuffer(cmd,view.positionInvMass,readback.handle,1,&p);
            vkCmdCopyBuffer(cmd,view.velocity,readback.handle,1,&v);
        }
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        const bool done=owner.finish();
        U sa;
        const bool a=batch.complete(done,sa);
        U created,lost;
        const auto* added=bp->getCreatedPairs(created);
        const auto* removed=bp->getDeletedPairs(lost);
        if(!done || sa!=expected || a!=(expected==0) ||
           *static_cast<U*>(shared.mapped)!=expected || created!=U(add<leaves) || lost!=U(drop<leaves) ||
           (created && (added[0].mVolA!=add || added[0].mVolB!=add+1)) ||
           (lost && (removed[0].mVolA!=drop || removed[0].mVolB!=drop+1)))
        {
            std::printf("Particle BP x=%g y=%g status=%x expected=%x created=%u lost=%u\n",
                        x,y,sa,expected,created,lost);
            return failure(__LINE__);
        }
        const auto* out=static_cast<V*>(readback.mapped);
        if(expected)
        {
            if(std::memcmp(out,pos,32) || std::memcmp(out+2,vel,32) ||
               before[0]!=left.committedBounds() || before[1]!=right.committedBounds()) return failure(__LINE__);
        }
        else if(!left.committedBounds() || !right.committedBounds() || out[0].x!=x+speed || out[1].x!=y) return failure(__LINE__);
        return !vk::hasBroadPhaseError(*bp);
    }

    bool run()
    {
        constexpr U none=leaves;
        if(!init() || !owner.begin() || !calibration.configure(step,settings,1.f,4,1,true,false)) return false;
        vk::ParticleBatch::Entry invalid[]={{left,step,1},{right,step,1}};
        if(batch.record(owner.cmd,*bp,cache,leaves,shared,invalid,2)) return false;
        invalid[1].leaf=3;
        step.iterations.updates=0;
        if(batch.record(owner.cmd,*bp,cache,leaves,shared,invalid,2)) return false;
        step.iterations.updates=5;
        U ignored;
        if(!owner.begin() || !batch.record(owner.cmd,*bp,cache,leaves,shared,invalid,2) ||
           batch.complete(false,ignored)) return false;
        // No contact at the endpoint. Swept motion alone creates the first pair.
        if(!frame(-2,4,20,false,false,0,none,none) ||
           !frame(-2,4,20,true,false,0,0,none) ||
           !frame(-2,4,20,false,false,0,none,0)) return failure(__LINE__);
        // Neither system may commit when the second fails prediction or
        // when the two valid proposed pairs overflow the one-pair budget.
        if(!frame(-2,4,10,true,true,4,none,none,true) ||
           !frame(-2,4,20,true,false,1024,none,none,false,true) ||
           !frame(-2,4,10,true,true,1u<<28,none,none) ||
           !frame(-2,4,20,true,true,0,0,none) ||
           !frame(-6,1,10,false,true,0,2,0) ||
           !frame(.4375f,0,20,false,false,0,0,2)) return failure(__LINE__);
        std::puts("Particle broad phase: PGS/TGS sweeps, mixed pair changes, prediction and late solve rollback, cancellation, overflow and retry passed");
        return true;
    }
};
