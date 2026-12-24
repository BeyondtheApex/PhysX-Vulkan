// SPDX-License-Identifier: Apache-2.0
#pragma once

struct Commands
{
    PxVulkanDevice gpu;
    VkCommandPool pool=VK_NULL_HANDLE;
    VkCommandBuffer cmd=VK_NULL_HANDLE;
    VkFence fence=VK_NULL_HANDLE;
    ~Commands()
    {
        vkDestroyCommandPool(gpu.device,pool,nullptr);
        vkDestroyFence(gpu.device,fence,nullptr);
    }
    bool init()
    {
        VkCommandPoolCreateInfo pc={};
        pc.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pc.queueFamilyIndex=gpu.queueFamily;
        VkFenceCreateInfo fc={};
        fc.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if(vkCreateCommandPool(gpu.device,&pc,nullptr,&pool) || vkCreateFence(gpu.device,&fc,nullptr,&fence))
            return false;
        VkCommandBufferAllocateInfo a={};
        a.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        a.commandPool=pool;
        a.commandBufferCount=1;
        return vkAllocateCommandBuffers(gpu.device,&a,&cmd)==VK_SUCCESS;
    }
    bool begin()
    {
        VkCommandBufferBeginInfo beginInfo={};
        beginInfo.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        return !vkResetCommandPool(gpu.device,pool,0) && !vkBeginCommandBuffer(cmd,&beginInfo);
    }
    bool finish(PxVulkanContext& ctx)
    {
        VkSubmitInfo submit={};
        submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount=1;
        submit.pCommandBuffers=&cmd;
        return !vkEndCommandBuffer(cmd) && !vkResetFences(gpu.device,1,&fence) &&
               !PxSubmitVulkan(ctx,submit,fence) && !vkWaitForFences(gpu.device,1,&fence,VK_TRUE,UINT64_MAX);
    }
};
