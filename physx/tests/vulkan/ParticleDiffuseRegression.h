// SPDX-License-Identifier: Apache-2.0
// SDK lifecycle regression. Read all slots, including the unpublished tail.
struct DiffuseFixture
{
    vk::ParticlePredict& io;
    PxVulkanParticleAndDiffuseBuffer* user=nullptr;
    vk::Buffer staging;
    std::vector<V> last;
    U capacity=0;
    explicit DiffuseFixture(vk::ParticlePredict& pass):io(pass) {}
    ~DiffuseFixture()
    {
        if(user) user->release();
        staging.destroy(io.device);
    }

    bool init(PxPBDParticleSystem& actor,U phase,U active,U maxCount,float base,bool mixed=false)
    {
        capacity=maxCount;
        user=PxCreateVulkanParticleAndDiffuseBuffer(PxGetPhysics(),active,capacity,io.ctx);
        if(!user || !staging.create(io.ctx,32ull*capacity,true) || !io.begin()) return false;
        const auto views=user->getVulkanViews();
        std::vector<V> position(active),speed(active,V{4,0,0,0});
        std::vector<U> phases(active,phase);
        for(U i=0;i<active;++i) position[i]={base+float(i%32),2,float(i/32),1};
        if(mixed) for(U i=2;i<active;i+=3) phases[i]=0;
        for(U i=0;i<active;i+=4096)
        {
            U length=PxMin(4096u,active-i);
            vkCmdUpdateBuffer(io.cmd,views.positionInvMass,16ull*i,16ull*length,position.data()+i);
            vkCmdUpdateBuffer(io.cmd,views.velocity,16ull*i,16ull*length,speed.data()+i);
            vkCmdUpdateBuffer(io.cmd,views.phase,4ull*i,4ull*length,phases.data()+i);
        }
        vkCmdFillBuffer(io.cmd,views.diffusePositionLife,0,16ull*capacity,0xcdcdcdcd);
        vkCmdFillBuffer(io.cmd,views.diffuseVelocity,0,16ull*capacity,0xcdcdcdcd);
        last.resize(2*capacity);
        std::memset(last.data(),0xcd,32ull*capacity);
        if(!io.finish()) return false;
        PxDiffuseParticleParams p;
        p.lifetime=8;
        p.threshold=0;
        p.kineticEnergyWeight=1;
        p.divergenceWeight=p.pressureWeight=0;
        user->setDiffuseParticleParams(p);
        user->setNbActiveParticles(active);
        user->raiseFlags(PxParticleBufferFlag::eALL);
        actor.addParticleBuffer(user);
        return true;
    }

    bool check(U live,bool unchanged=false,bool gravity=false)
    {
        if(user->getNbActiveDiffuseParticles()!=live || !io.begin()) return false;
        const auto v=user->getVulkanViews();
        const VkBufferCopy a={0,0,16ull*capacity},b={0,16ull*capacity,16ull*capacity};
        vkCmdCopyBuffer(io.cmd,v.diffusePositionLife,staging.handle,1,&a);
        vkCmdCopyBuffer(io.cmd,v.diffuseVelocity,staging.handle,1,&b);
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(io.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        if(!io.finish()) return false;
        const auto* data=static_cast<const V*>(staging.mapped);
        for(U i=0;i<live;++i)
        {
            const V& pos=data[i];
            const V& vel=data[i+capacity];
            if(!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z) || !(pos.w>0 && pos.w<=8) ||
               !(vel.x>0) || !(gravity?vel.y<0:vel.y==0) || vel.z!=0 || vel.w!=0) return false;
        }
        const U first=unchanged?0:live;
        for(U i=first;i<2*capacity;i+=capacity)
            if(std::memcmp(data+i,last.data()+i,16ull*(capacity-first))) return false;
        std::memcpy(last.data(),data,32ull*capacity);
        return true;
    }
};
