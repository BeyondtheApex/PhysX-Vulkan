// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <PxVulkanDevice.h>
#include <atomic>
#include <mutex>

// The sample owns a second logical device. Keep the instance from the
// original context alive until the renderer and all its contexts are gone.
class RendererDevice final : public physx::PxVulkanDeviceOwner
{
    std::mutex queueMutex;
    std::atomic<unsigned> refs{1};
    unsigned submissions=0;
    physx::PxVulkanExternalDeviceDesc desc;
public:
    void acquireReference() override { ++refs; }
    void release() override { --refs; }
    void lockQueue() override { queueMutex.lock(); ++submissions; }
    void unlockQueue() override { queueMutex.unlock(); }
    ~RendererDevice()
    {
        if(desc.handles.device) vkDestroyDevice(desc.handles.device,nullptr);
    }

    physx::PxVulkanContext* create(physx::PxFoundation& foundation,physx::PxVulkanContext& original)
    {
        auto source=physx::PxGetVulkanDevice(original);
        desc.handles={source.instance,source.physicalDevice,VK_NULL_HANDLE,source.queueFamily};
        desc.instanceApiVersion=physx::PxGetVulkanDeviceCapabilities(original).apiVersion;
        desc.owner=this;
        // Intentionally enable no optional features on this logical device.
        const float priority=1.f;
        VkDeviceQueueCreateInfo q={};
        q.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        q.queueFamilyIndex=source.queueFamily;
        q.queueCount=1;
        q.pQueuePriorities=&priority;
        VkDeviceCreateInfo createInfo={};
        createInfo.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        createInfo.queueCreateInfoCount=1;
        createInfo.pQueueCreateInfos=&q;
        VkDevice device=VK_NULL_HANDLE;
        if(vkCreateDevice(source.physicalDevice,&createInfo,nullptr,&device)!=VK_SUCCESS) return nullptr;
        desc.handles.device=device;
        vkGetDeviceQueue(device,source.queueFamily,0,&desc.queue);
        return physx::PxCreateVulkanContextFromDevice(foundation,desc);
    }

    bool verifyAfterRelease()
    {
        if(refs!=1 || !submissions) return false;
        VkFenceCreateInfo info={};
        info.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence;
        VkDevice device=desc.handles.device;
        if(vkCreateFence(device,&info,nullptr,&fence)!=VK_SUCCESS) return false;
        VkSubmitInfo submit={};
        submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        lockQueue();
        const VkResult result=vkQueueSubmit(desc.queue,1,&submit,fence);
        unlockQueue();
        const bool ok=result==VK_SUCCESS && vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX)==VK_SUCCESS;
        vkDestroyFence(device,fence,nullptr);
        return ok;
    }
};
