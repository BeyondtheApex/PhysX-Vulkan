// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace sharedDevice
{
using namespace physx;
struct Owner final : PxVulkanDeviceOwner
{
    std::mutex mutex;
    std::atomic<int> refs{1};
    unsigned submits=0;
    void acquireReference() override { ++refs; }
    void release() override { --refs; }
    void lockQueue() override { mutex.lock(); ++submits; }
    void unlockQueue() override { mutex.unlock(); }
};

struct Client
{
    PxVulkanContext* ctx;
    ~Client() { if(ctx) ctx->release(); }
};

// Interleave submissions from both contexts. Never wait while holding the
// shared mutex. Retire both producers with a final fence in queue order.
bool concurrent(Owner& owner,PxVulkanContext& a,PxVulkanContext& b,VkDevice device)
{
    const bool sync=(PxGetVulkanDeviceCapabilities(b).enabledFeatures &
                     PxVulkanDeviceFeature::eSYNCHRONIZATION_2)!=0;
    std::atomic<bool> ok{true};
    VkFenceCreateInfo info={};
    info.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence;
    if(vkCreateFence(device,&info,nullptr,&fence)!=VK_SUCCESS) return false;
    VkSubmitInfo legacy={};
    legacy.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
#if defined(VK_VERSION_1_3)
    VkSubmitInfo2 modern={};
    modern.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    if(PxSubmitVulkan2(a,modern)!=VK_ERROR_FEATURE_NOT_PRESENT) ok=false;
#else
    PX_UNUSED(sync);
#endif
    const unsigned start=owner.submits;
    std::thread worker([&] {
        for(int i=0;i<64;++i)
            if(PxSubmitVulkan(a,legacy)!=VK_SUCCESS) ok=false;
    });
    for(int i=0;i<64;++i)
    {
#if defined(VK_VERSION_1_3)
        if(sync)
        {
            if(PxSubmitVulkan2(b,modern)!=VK_SUCCESS) ok=false;
            continue;
        }
#endif
        if(PxSubmitVulkan(b,legacy)!=VK_SUCCESS) ok=false;
    }
    worker.join();
    if(PxSubmitVulkan(a,legacy,fence)!=VK_SUCCESS ||
       vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX)!=VK_SUCCESS) ok=false;
    vkDestroyFence(device,fence,nullptr);
    return ok && owner.submits-start==129;
}

bool timeline(PxVulkanContext& ctx,VkDevice device)
{
    const PxU32 enabled=PxGetVulkanDeviceCapabilities(ctx).enabledFeatures;
    if(!(enabled & PxVulkanDeviceFeature::eTIMELINE_SEMAPHORE)) return true;
    VkSemaphoreTypeCreateInfo type={};
    type.sType=VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type.semaphoreType=VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo info={};
    info.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    info.pNext=&type;
    VkSemaphore sem;
    if(vkCreateSemaphore(device,&info,nullptr,&sem)!=VK_SUCCESS) return false;
    const uint64_t value=0x10001u;
    VkResult result;
#if defined(VK_VERSION_1_3)
    if(enabled & PxVulkanDeviceFeature::eSYNCHRONIZATION_2)
    {
        VkSemaphoreSubmitInfo signal={};
        signal.sType=VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        signal.semaphore=sem;
        signal.value=value;
        signal.stageMask=VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        VkSubmitInfo2 submit={};
        submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        submit.signalSemaphoreInfoCount=1;
        submit.pSignalSemaphoreInfos=&signal;
        result=PxSubmitVulkan2(ctx,submit);
    }
    else
#endif
    {
        VkTimelineSemaphoreSubmitInfo signal={};
        signal.sType=VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        signal.signalSemaphoreValueCount=1;
        signal.pSignalSemaphoreValues=&value;
        VkSubmitInfo submit={};
        submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.pNext=&signal;
        submit.signalSemaphoreCount=1;
        submit.pSignalSemaphores=&sem;
        result=PxSubmitVulkan(ctx,submit);
    }
    VkSemaphoreWaitInfo wait={};
    wait.sType=VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wait.semaphoreCount=1;
    wait.pSemaphores=&sem;
    wait.pValues=&value;
    uint64_t completed=0;
    const bool ok=result==VK_SUCCESS && vkWaitSemaphores(device,&wait,UINT64_MAX)==VK_SUCCESS &&
        vkGetSemaphoreCounterValue(device,sem,&completed)==VK_SUCCESS && completed==value;
    vkDestroySemaphore(device,sem,nullptr);
    return ok;
}

bool checkDevice(PxFoundation& foundation,vk::Context& original,Errors& errors)
{
    const auto caps=PxGetVulkanDeviceCapabilities(original);
    Owner owner;
    PxVulkanExternalDeviceDesc desc;
    desc.owner=&owner;
    desc.instanceApiVersion=caps.apiVersion;
    desc.handles=PxGetVulkanDevice(original);
    desc.queue=original.queue;
    desc.enabledFeatures=caps.enabledFeatures;
    for(int i=0;i<7;++i)
    {
        auto bad=desc;
        switch(i)
        {
        case 0: bad.owner=nullptr; break;
        case 1: bad.instanceApiVersion=VK_API_VERSION_1_1; break;
        case 2: bad.handles.device=VK_NULL_HANDLE; break;
        case 3: bad.queue=VK_NULL_HANDLE; break;
        case 4: bad.handles.queueFamily=UINT32_MAX; break;
        case 5: bad.enabledFeatures|=0x80000000u; break;
        case 6: bad.handles.physicalDevice=VK_NULL_HANDLE; break;
        }
        errors.reject=true;
        Client invalid{PxCreateVulkanContextFromDevice(foundation,bad)};
        if(invalid.ctx || errors.reject || owner.refs!=1) return false;
    }
    {
        // A cache allocation failure must release the owner's reference
        // without tearing down the borrowed device or reporting bad input.
        fault::countdown=1;
        Client failed{PxCreateVulkanContextFromDevice(foundation,desc)};
        if(failed.ctx || fault::pending || fault::countdown || owner.refs!=1) return false;
    }
    {
        Client full{PxCreateVulkanContextFromDevice(foundation,desc)};
        desc.instanceApiVersion=VK_API_VERSION_1_2;
        desc.enabledFeatures=0;
        Client basic{PxCreateVulkanContextFromDevice(foundation,desc)};
        if(!full.ctx || !basic.ctx || owner.refs!=3) return false;
        const auto limited=PxGetVulkanDeviceCapabilities(*basic.ctx);
        const auto actual=PxGetVulkanDeviceCapabilities(*full.ctx);
        if(limited.apiVersion!=VK_API_VERSION_1_2 || limited.enabledFeatures ||
           (limited.supportedFeatures & ~PxU32(PxVulkanDeviceFeature::eTIMELINE_SEMAPHORE)) ||
           actual.supportedFeatures!=caps.supportedFeatures || actual.enabledFeatures!=caps.enabledFeatures ||
           actual.timestampValidBits!=caps.timestampValidBits || actual.timestampPeriod!=caps.timestampPeriod ||
           !concurrent(owner,*basic.ctx,*full.ctx,original.device) || !timeline(*full.ctx,original.device)) return false;
    }
    if(owner.refs!=1) return false;
    std::printf("Vulkan shared device: 7 rejections, 129 concurrent queue submissions, "
        "api=%08x supported=%x enabled=%x timestamp=%u period=%g ns\n",
        caps.apiVersion,caps.supportedFeatures,caps.enabledFeatures,caps.timestampValidBits,caps.timestampPeriod);
    return true;
}
}
