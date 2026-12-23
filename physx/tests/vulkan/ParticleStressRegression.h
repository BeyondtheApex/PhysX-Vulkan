// SPDX-License-Identifier: Apache-2.0
bool stressParticles(vk::Context& ctx,PxPhysics& physics)
{
    constexpr U n=128;
    vk::ParticlePredict pass(ctx);
    vk::ParticleBindings left(ctx),right(ctx);
    vk::ParticleCalibration calibration;
    vk::ParticleParameters p;
    p.x=p.y=p.z=16;
    Case c(n,0);
    vk::ParticleStep step={};
    step.grid={n,groups,materials,stride,16,16,16,0,0,-9.81f,0,0,0};
    step.groups=c.meta.data()+1+n;
    step.materials=c.meta.data()+1+n+groups;
    struct Resources
    {
        PxVulkanParticleBuffer* a;
        PxVulkanParticleBuffer* b;
        VkDevice device;
        vk::Buffer host;
        ~Resources()
        {
            if(a) a->release();
            if(b) b->release();
            host.destroy(device);
        }
    } resources={PxCreateVulkanParticleBuffer(physics,n,ctx),PxCreateVulkanParticleBuffer(physics,n,ctx),ctx.device,{}};
    auto* a=resources.a;
    auto* b=resources.b;
    auto& host=resources.host;
    if(!pass.init() || !pass.begin() || !a || !b || !host.create(ctx,64*n,true)) return false;
    for(auto* obj:{a,b})
    {
        auto v=obj->getVulkanViews();
        vkCmdUpdateBuffer(pass.cmd,v.positionInvMass,0,16*n,c.state.data());
        vkCmdUpdateBuffer(pass.cmd,v.velocity,0,16*n,c.state.data()+n);
        vkCmdUpdateBuffer(pass.cmd,v.phase,0,4*n,c.meta.data()+1);
        obj->setNbActiveParticles(n);
    }
    if(!pass.finish() || !left.add(*a) || !right.add(*b)) return false;
    U rejects=0;
    const auto av=a->getVulkanViews(),bv=b->getVulkanViews();
    for(U i=0;i<512;++i)
    {
        if(!calibration.configure(step,p,1.f/60,4,1,i%2!=0,i%4==3)) return false;
        // Only the left system gets a bad phase. Recovery must not
        // advance its time or affect the next valid frame in either system.
        U status;
        if(i%17==1)
        {
            a->raiseFlags(PxParticleBufferFlag::eUPDATE_PHASE);
            if(!pass.begin()) return false;
            vkCmdFillBuffer(pass.cmd,av.phase,0,4,groups);
            if(!left.recordMain(pass.cmd,step) || left.complete(pass.finish(),status) || status!=4) return false;
            ++rejects;
        }
        if(!pass.begin()) return false;
        if(i%17==1) vkCmdUpdateBuffer(pass.cmd,av.phase,0,4,c.meta.data()+1);
        if(!left.recordMain(pass.cmd,step) || !right.recordMain(pass.cmd,step)) return false;
        U j=0;
        for(auto h:{av.positionInvMass,av.velocity,bv.positionInvMass,bv.velocity})
        {
            const VkBufferCopy copy={0,16ull*n*j++,16*n};
            vkCmdCopyBuffer(pass.cmd,h,host.handle,1,&copy);
        }
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        bool done=pass.finish();
        U other;
        const bool ok=left.complete(done,status);
        const bool ok2=right.complete(done,other);
        if(!ok || !ok2 || std::memcmp(host.mapped,static_cast<char*>(host.mapped)+32*n,32*n))
        {
            std::printf("Frame failure %u status %u %u\n",i,status,other);
            return false;
        }
    }
    const bool changed=std::memcmp(host.mapped,c.state.data(),16*n)!=0;
    std::printf("Resident twin systems: 512 frames, %u retries, %u words matched, position changed %d\n",rejects,512*n*8,int(changed));
    return changed;
}
