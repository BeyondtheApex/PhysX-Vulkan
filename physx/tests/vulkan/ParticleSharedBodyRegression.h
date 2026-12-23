// SPDX-License-Identifier: Apache-2.0
struct SharedBodyChecks
{
    using Batch=vk::ParticleConstraintBatch;
    using View=PxVulkanParticleSystemViews;
    struct Observer final : PxVulkanParticleSystemCallback
    {
        bool reject=false;
        bool onBegin(const View&,VkCommandBuffer) override { return true; }
        bool onAdvance(const View& v,VkCommandBuffer cmd) override
        {
            if(reject) vkCmdFillBuffer(cmd,v.status,0,4,0x40000000);
            return true;
        }
        bool onPostSolve(const View&,VkCommandBuffer) override { return true; }
    } observer;
    struct System
    {
        vk::Buffer rows,shapes,contacts;
        vk::ParticlePrimitiveBatch list={};
        Batch batch={};
        vk::ParticleStep step={};
        View view={};
        PxVulkanParticleBuffer* user=nullptr;
    } inputs[3];
    vk::ComputePass& owner;
    vk::Buffer table,cache,status,host;
    vk::ParticleBindings first,second,third;
    vk::ParticleBindings* bindings[3];
    vk::ParticleBatch group;
    Case c;
    vk::ParticleParameters parameters;
    vk::ParticleCalibration calibration;
    explicit SharedBodyChecks(vk::ComputePass& queue)
        :owner(queue),first(queue.ctx),second(queue.ctx),third(queue.ctx),bindings{&first,&second,&third},c(1,0) {}
    ~SharedBodyChecks()
    {
        for(auto& s:inputs)
        {
            if(s.user) s.user->release();
            for(auto* b:{&s.rows,&s.shapes,&s.contacts}) b->destroy(owner.device);
        }
        for(auto* b:{&table,&cache,&status,&host}) b->destroy(owner.device);
    }
    bool init()
    {
        auto alloc=[&](vk::Buffer& b,PxU64 words) { return b.create(owner.ctx,4*words,true); };
        if(!alloc(table,100) || !alloc(cache,48) || !alloc(status,1) || !alloc(host,24)) return false;
        parameters.x=parameters.y=parameters.z=8;
        parameters.shapeContactDistance=.125f;
        c.meta[2]=0;
        for(U i=0;i<3;++i)
        {
            auto& s=inputs[i];
            auto& step=s.step;
            if(!alloc(s.shapes,32) || !alloc(s.rows,Batch::words(2,3)) ||
               !alloc(s.contacts,vk::ParticlePrimitives::words(1,2))) return false;
            s.user=PxCreateVulkanParticleBuffer(PxGetPhysics(),1,owner.ctx);
            if(!s.user) return false;
            s.user->setNbActiveParticles(1);
            if(!bindings[i]->add(*s.user)) return false;
            s.batch={table,s.rows,1,3,0};
            s.list={s.shapes,i==1?2u:1u,s.contacts,i==2?0u:2u};
            auto* shapes=static_cast<vk::ParticlePrimitive*>(s.shapes.mapped);
            for(U j=0;j<s.list.count;++j)
            {
                // System two is last in one schedule and has no hits.
                const float x=i==2?-4.f:float(i+j)/32.f;
                shapes[j]={PxVec4(x,0,0,0),PxVec4(0,0,0,1),PxVec4(0.f),1,2*i+j,0,0};
            }
            step.grid={1,groups,materials,stride,0,0,0,0,0,0,0,0,0};
            step.groups=c.meta.data()+2;
            step.materials=step.groups+groups;
            step.shapeRestOffset=.0625f;
            step.primitives=&s.list;
            step.constraints=&s.batch;
            step.reportConstraints=true;
            step.views=&s.view;
            s.view.nbParticles=1;
            s.view.status=status.handle;
        }
        inputs[1].step.callback=&observer;
        return true;
    }
    enum Scenario { wrongSchedule,alias,cancel,overflow,callback,accepted };
    bool runFrame(bool tgs,bool reverse,Scenario scenario)
    {
        if(!owner.begin()) return false;
        auto cmd=owner.cmd;
        auto* body=static_cast<U*>(table.mapped);
        std::memset(body,0,100*4);
        body[0]=body[1]=1;
        body[2]=0xffffffffu;
        body[4+32+3]=word(1.f);
        body[4+32+19]=0x12345678u;
        body[4+32+23]=0x87654321u;
        // A body without contacts advances exactly once. The Y lock
        // affects linear motion. Angular motion remains in solver space.
        const U idle=4+64;
        body[idle+3]=word(1.f);
        body[idle+7]=2;
        body[idle+16]=word(.25f);
        body[idle+17]=word(.5f);
        body[idle+22]=word(-.125f);
        body[idle+27]=0x7fe12345u;
        body[idle+31]=0xfedcba98u;
        U before[100];
        std::memcpy(before,body,sizeof(before));
        vkCmdFillBuffer(cmd,status.handle,0,4,0);
        observer.reject=scenario==callback;
        inputs[1].list.limit=scenario==overflow?1:2;
        inputs[1].batch.rows=scenario==alias?inputs[0].rows:inputs[1].rows;
        for(U i=0;i<3;++i)
        {
            auto& s=inputs[i];
            parameters.disableSelfCollision=i==1;
            if(!calibration.configure(s.step,parameters,.125f,1,
                                      (scenario==wrongSchedule && i==1)?2:1,tgs,false)) return false;
            s.user->raiseFlags(PxParticleBufferFlag::eALL);
            auto v=s.user->getVulkanViews();
            const U phase=0x400000u;
            const PxVec4 p(0,0,0,1),vel(0.f);
            vkCmdUpdateBuffer(cmd,v.positionInvMass,0,16,&p);
            vkCmdUpdateBuffer(cmd,v.velocity,0,16,&vel);
            vkCmdUpdateBuffer(cmd,v.phase,0,4,&phase);
        }
        const U a=reverse?2:0,b=reverse?0:2;
        const vk::ParticleBatch::Entry entries[]={
            {*bindings[a],inputs[a].step,a},{second,inputs[1].step,1},{*bindings[b],inputs[b].step,b}};
        bool recorded=group.recordIndependent(cmd,owner.ctx,cache,status,entries,3);
        U fault=0;
        if(!recorded) return scenario==wrongSchedule || scenario==alias;
        if(scenario<=cancel)
        {
            bool ok=group.complete(false,fault);
            return !ok && scenario==cancel && !std::memcmp(before,body,sizeof(before));
        }
        vk::particleEventBarrier(cmd);
        for(U i=0;i<3;++i)
        {
            const auto v=inputs[i].user->getVulkanViews();
            VkBufferCopy p={0,32ull*i,16},vel={0,32ull*i+16,16};
            vkCmdCopyBuffer(cmd,v.positionInvMass,host.handle,1,&p);
            vkCmdCopyBuffer(cmd,v.velocity,host.handle,1,&vel);
        }
        const bool ok=group.complete(owner.finish(),fault);
        const bool success=scenario==accepted;
        const U expected=scenario==overflow?U(vk::ParticlePrimitives::overflow):scenario==callback?0x40000000u:0u;
        if(ok!=success || fault!=expected) return false;

        // Each particle has unit inverse mass. The shared body has unit
        // inverse mass and zero angular response. The second iteration is
        // a velocity iteration. TGS uses accumulated motion and PGS
        // projects the current velocity over dt. Here these are equal.
        const float depth[]={.0625f,.109375f,0.f};
        const float firstMotion=.35f*(depth[0]+2*depth[1])/3;
        auto* out=static_cast<PxVec4*>(host.mapped);
        float weighted=0;
        for(U i=0;i<3;++i)
        {
            const float initial=.35f*depth[i];
            float x=success && i<2?initial+.35f*(depth[i]-initial-firstMotion):0.f;
            if(!out[2*i].isFinite() || !out[2*i+1].isFinite() ||
               std::fabs(out[2*i].x-x)>1.e-7f || std::fabs(out[2*i+1].x-8*x)>1.e-6f) return false;
            weighted+=x*(i+1);
        }
        const U vx=4+32+16;
        float rigid=0;
        std::memcpy(&rigid,body+vx,4);
        if(!std::isfinite(rigid) || std::fabs(rigid+8*weighted/3)>1.e-6f) return false;
        if(success)
        {
            float motion=0;
            std::memcpy(&motion,body+vx+8,4);
            if(!std::isfinite(motion) || std::fabs(motion+firstMotion)>1.e-7f) return false;
            before[idle+24]=word(.03125f);
            before[idle+30]=word(-.015625f);
            before[vx]=body[vx];
            before[vx+8]=body[vx+8];
        }
        return !std::memcmp(before,body,sizeof(before));
    }
    bool run()
    {
        if(!init()) return false;
        for(U schedule=0;schedule<4;++schedule)
            for(auto scenario:{wrongSchedule,alias,cancel,overflow,accepted,callback,accepted})
                if(!runFrame((schedule&1)!=0,(schedule&2)!=0,scenario))
                {
                    std::printf("Shared particle body failure schedule=%u scenario=%u\n",schedule,U(scenario));
                    return false;
                }
        std::puts("Shared particle body: PGS/TGS, 1+2+0 contacts, both orders, cancellation, late rollback and retry passed");
        return true;
    }
};
