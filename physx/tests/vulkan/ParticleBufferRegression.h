// SPDX-License-Identifier: Apache-2.0
#ifndef TEST_CUDA
#include "PxVulkanParticleBuffer.h"

static bool transferParticles(const PxVulkanParticleViews& v,PxU32 n,PxU32 d)
{
    auto& ctx=*v.context;
    sceneread::Client client;
    if(!client.init(ctx) || vkResetCommandPool(client.device,client.pool,0)!=VK_SUCCESS) return false;
    const VkBuffer buffers[]={v.positionInvMass,v.velocity,v.phase,v.diffusePositionLife,v.diffuseVelocity};
    const PxU32 lengths[]={4*n,4*n,n,4*d,4*d};
    const PxU32 total=9*n+8*d;
    if(total>sceneread::size) return false;
    auto cmd=client.cmds[0];
    VkCommandBufferBeginInfo begin={};
    begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if(vkBeginCommandBuffer(cmd,&begin)!=VK_SUCCESS) return false;
    for(PxU32 i=0;i<5;++i)
    {
        if(!lengths[i]) { if(buffers[i]) return false; continue; }
        if(!buffers[i]) return false;
        vkCmdFillBuffer(cmd,buffers[i],0,4*lengths[i],0x12345000+i);
    }
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&b,0,nullptr,0,nullptr);
    VkDeviceSize offset=0;
    for(PxU32 i=0;i<5;++i) if(lengths[i])
    {
        const VkBufferCopy copy={0,offset,4*lengths[i]};
        vkCmdCopyBuffer(cmd,buffers[i],client.host.buffer,1,&copy);
        offset+=copy.size;
    }
    b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
    if(vkEndCommandBuffer(cmd)!=VK_SUCCESS) return false;
    VkSubmitInfo submit={};
    submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount=1;
    submit.pCommandBuffers=&cmd;
    if(PxSubmitVulkan(ctx,submit,client.fence)!=VK_SUCCESS ||
       vkWaitForFences(client.device,1,&client.fence,VK_TRUE,UINT64_MAX)!=VK_SUCCESS) return false;
    const auto* actual=static_cast<const PxU32*>(client.host.mapped);
    for(PxU32 i=0;i<5;++i)
        for(PxU32 k=0;k<lengths[i];++k)
            if(*actual++!=0x12345000+i) return false;
    return true;
}

static bool testVulkanParticleBuffers(PxPhysics& physics,DeviceContext& ctx,Errors& errors)
{
    const auto invalid=[&](const char* part) {
        errors.expectedError=part;
        errors.expectedCode=PxErrorCode::eINVALID_PARAMETER;
    };
    invalid("Vulkan particle capacity");
    if(PxCreateVulkanParticleBuffer(physics,0,ctx) || errors.expectedError) return false;
    invalid("Vulkan particle capacity");
    if(PxCreateVulkanParticleAndDiffuseBuffer(physics,1,0xffffffff,ctx) || errors.expectedError) return false;
    auto* regular=PxCreateVulkanParticleBuffer(physics,513,ctx);
    auto* diffuse=PxCreateVulkanParticleAndDiffuseBuffer(physics,513,257,ctx);
    auto* empty=PxCreateVulkanParticleAndDiffuseBuffer(physics,5,0,ctx);
    const auto run=[&]() {
        if(!regular || !diffuse || !empty || regular->getUniqueId()==diffuse->getUniqueId() ||
           regular->getMaxParticles()!=513 || regular->getNbActiveParticles()!=0 ||
           regular->getFlatListStartIndex()!=0 || diffuse->getMaxDiffuseParticles()!=257 ||
           diffuse->getNbActiveDiffuseParticles()!=0 || regular->getVulkanViews().context!=&ctx) return false;
        PxParticleBuffer* base=regular;
        base->setName("granular");
        base->setNbActiveParticles(512);
        base->raiseFlags(PxParticleBufferFlag::eUPDATE_PHASE);
        invalid("Active particles");
        base->setNbActiveParticles(514);
        if(errors.expectedError || base->getNbActiveParticles()!=512 || std::strcmp(base->getName(),"granular")) return false;
        diffuse->setMaxActiveDiffuseParticles(128);
        invalid("Diffuse limit");
        diffuse->setMaxActiveDiffuseParticles(258);
        if(errors.expectedError) return false;
        auto params=diffuse->getDiffuseParticleParams();
        if(params.lifetime!=5.f || params.threshold!=100.f) return false;
        params.lifetime=3.f;
        params.useAccurateVelocity=true;
        diffuse->setDiffuseParticleParams(params);
        if(diffuse->getDiffuseParticleParams().lifetime!=3.f ||
           !diffuse->getDiffuseParticleParams().useAccurateVelocity) return false;
        errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
        errors.expectedError="getVulkanViews";
        if(base->getPositionInvMasses() || errors.expectedError) return false;
        return transferParticles(regular->getVulkanViews(),513,0) &&
               transferParticles(diffuse->getVulkanViews(),513,257) &&
               transferParticles(empty->getVulkanViews(),5,0);
    };
    const bool ok=run();
    if(regular) regular->release();
    if(diffuse) diffuse->release();
    if(empty) empty->release();
    if(!ok) return false;
    auto* owned=PxCreateVulkanContext(PxGetFoundation(),regressionDevice::config);
    if(!owned) return false;
    auto* retained=PxCreateVulkanParticleBuffer(physics,31,*owned);
    owned->release();
    if(!retained) return false;
    const bool retainedOK=transferParticles(retained->getVulkanViews(),31,0);
    retained->release();
    if(retainedOK) std::puts("Vulkan particle buffers: regular, diffuse, zero diffuse, retained device and guards passed");
    return retainedOK;
}
#endif

struct ParticleReleaseCheck : PxDeletionListener
{
    const PxBase* expected=nullptr;
    PxU32 releases=0;
    void onRelease(const PxBase* object,void* data,PxDeletionEventFlag::Enum event) override
    {
        if(object==expected && data==this && event==PxDeletionEventFlag::eMEMORY_RELEASE) ++releases;
    }
    bool start(PxPhysics& physics,DeviceContext& ctx)
    {
#ifdef TEST_CUDA
        auto* a=physics.createParticleBuffer(127,&ctx);
        auto* b=physics.createParticleAndDiffuseBuffer(71,43,&ctx);
#else
        auto* a=PxCreateVulkanParticleBuffer(physics,127,ctx);
        auto* b=PxCreateVulkanParticleAndDiffuseBuffer(physics,71,43,ctx);
#endif
        if(!a || !b)
        {
            if(a) a->release();
            if(b) b->release();
            return false;
        }
        physics.registerDeletionListener(*this,PxDeletionEventFlag::eMEMORY_RELEASE);
        expected=a;
        a->userData=this;
        a->release();
        expected=b;
        b->userData=this;
        const bool ok=releases==1;
#ifdef TEST_CUDA
        b->release();
        physics.unregisterDeletionListener(*this);
#endif
        // Vulkan's diffuse buffer must keep the context alive and be
        // released automatically at SDK teardown.
        return ok;
    }
    bool verify() const
    {
        std::printf("Particle memory release events: %u\n",releases);
        return releases==2;
    }
};
