// SPDX-License-Identifier: Apache-2.0
bool boundFrame(vk::ParticlePredict& pass,const vk::ParticleStep& step,const Case& c,const Case& first)
{
    auto& ctx=pass.ctx;
    const U n=c.n,a=n/3,b=n-a;
    auto* regular=PxCreateVulkanParticleBuffer(PxGetPhysics(),a,ctx);
    auto* diffuse=PxCreateVulkanParticleAndDiffuseBuffer(PxGetPhysics(),b,7,ctx);
    vk::Buffer host;
    vk::ParticleBindings bindings(ctx);
    auto run=[&]() {
        if(!regular || !diffuse || !host.create(ctx,36*n,true,false,true)) return false;
        regular->setNbActiveParticles(a);
        diffuse->setNbActiveParticles(b);
        diffuse->setMaxActiveDiffuseParticles(0);
        const auto left=regular->getVulkanViews(),right=diffuse->getVulkanViews();
        if(!bindings.add(*diffuse) || !bindings.add(*regular) || bindings.add(*regular) || bindings.size()!=2) return false;
        auto write=[&](VkBuffer dst,const void* data,U bytes) {
            for(U i=0;i<bytes;i+=65536)
                vkCmdUpdateBuffer(pass.cmd,dst,i,std::min(65536u,bytes-i),static_cast<const char*>(data)+i);
        };
        auto upload=[&](const PxVulkanParticleViews& v,U at,U count) {
            write(v.positionInvMass,c.state.data()+at,16*count);
            write(v.velocity,c.state.data()+n+at,16*count);
            write(v.phase,c.meta.data()+1+at,4*count);
        };
        auto read=[&](const PxVulkanParticleViews& v,U at,U count) {
            const VkBufferCopy pos={0,16ull*at,16ull*count},vel={0,16ull*(n+at),16ull*count};
            const VkBufferCopy phase={0,32ull*n+4ull*at,4ull*count};
            vkCmdCopyBuffer(pass.cmd,v.positionInvMass,host.handle,1,&pos);
            vkCmdCopyBuffer(pass.cmd,v.velocity,host.handle,1,&vel);
            vkCmdCopyBuffer(pass.cmd,v.phase,host.handle,1,&phase);
        };
        if(!pass.begin()) return false;
        upload(left,0,a);
        upload(right,a,b);
        if(!bindings.recordMain(pass.cmd,step)) return false;
        const bool unchanged=!bindings.remove(*regular) && !diffuse->getFlatListStartIndex();
        regular->raiseFlags(PxParticleBufferFlag::eUPDATE_PHASE);
        read(left,0,a);
        read(right,a,b);
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        U status=0;
        if(!bindings.complete(pass.finish(),status) || !unchanged || diffuse->getFlatListStartIndex()!=a ||
           regular->getFlatListStartIndex()!=0 || std::memcmp(host.mapped,first.state.data(),32*n) ||
           std::memcmp(static_cast<U*>(host.mapped)+8*n,c.meta.data()+1,4*n)) return false;

        // The in-flight phase flag must be consumed even after a failed retry.
        // Change the preceding count on the second retry to move the pending offset.
        diffuse->setNbActiveParticles(b-1);
        for(U attempt=0;attempt<2;++attempt)
        {
            if(attempt) regular->setNbActiveParticles(a-1);
            if(!pass.begin()) return false;
            if(!attempt) vkCmdFillBuffer(pass.cmd,left.phase,0,4,groups);
            if(!bindings.recordMain(pass.cmd,step)) return false;
            const bool done=pass.finish();
            if(bindings.complete(done,status) || !done || status!=4 || diffuse->getFlatListStartIndex()!=a) return false;
        }
        if(!pass.begin()) return false;
        write(left.phase,c.meta.data()+1,4);
        if(!bindings.recordMain(pass.cmd,step) || !bindings.complete(pass.finish(),status) ||
           diffuse->getFlatListStartIndex()!=a-1) return false;
        vk::ParticleStep calibrated=step;
        vk::ParticleCalibration parameters;
        calibrated.boundary=nullptr;
        if(!parameters.configure(calibrated,vk::ParticleParameters(),1.f/60,4,1,true,false) ||
           !pass.begin() || !bindings.recordMain(pass.cmd,calibrated) ||
           !bindings.complete(pass.finish(),status)) return false;
        if(!bindings.remove(*diffuse) || diffuse->getFlatListStartIndex()!=0 || bindings.size()!=1) return false;
        regular->release();
        regular=nullptr;
        return !bindings.size();
    };
    const bool ok=run();
    if(regular) regular->release();
    if(diffuse) diffuse->release();
    host.destroy(pass.device);
    return ok;
}
