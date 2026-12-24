// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <PxVulkanDevice.h>

struct RegressionAllocation
{
    VkDevice device=VK_NULL_HANDLE;
    VkBuffer buffer=VK_NULL_HANDLE;
    VkDeviceMemory memory=VK_NULL_HANDLE;
    void* mapped=nullptr;
    bool init(physx::PxVulkanDevice d,VkDeviceSize bytes,bool host)
    {
        device=d.device;
        VkBufferCreateInfo info={};
        info.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        info.size=bytes;
        if(vkCreateBuffer(device,&info,nullptr,&buffer)!=VK_SUCCESS) return false;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device,buffer,&req);
        VkPhysicalDeviceMemoryProperties props;
        vkGetPhysicalDeviceMemoryProperties(d.physicalDevice,&props);
        const VkMemoryPropertyFlags flags=host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT :
                                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        VkMemoryAllocateInfo alloc={};
        alloc.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize=req.size;
        for(unsigned i=0;i<props.memoryTypeCount;++i)
            if((req.memoryTypeBits&(1u<<i)) && (props.memoryTypes[i].propertyFlags&flags)==flags)
            {
                alloc.memoryTypeIndex=i;
                return vkAllocateMemory(device,&alloc,nullptr,&memory)==VK_SUCCESS &&
                       vkBindBufferMemory(device,buffer,memory,0)==VK_SUCCESS &&
                       (!host || vkMapMemory(device,memory,0,VK_WHOLE_SIZE,0,&mapped)==VK_SUCCESS);
            }
        return false;
    }
    ~RegressionAllocation()
    {
        if(mapped) vkUnmapMemory(device,memory);
        if(buffer) vkDestroyBuffer(device,buffer,nullptr);
        if(memory) vkFreeMemory(device,memory,nullptr);
    }
};
