// SPDX-License-Identifier: Apache-2.0
#pragma once

struct Particles
{
    PxVec4 position[count],velocity[count];
    PxU32 phase[count];
};

#ifdef TEST_CUDA
using Context=PxCudaContextManager;
static bool transfer(Context& ctx,PxParticleBuffer& user,Particles& data,bool upload)
{
    ctx.acquireContext();
    auto copy=[&](void* dst,void* src,size_t size) {
        auto* driver=ctx.getCudaContext();
        const CUdeviceptr address=reinterpret_cast<CUdeviceptr>(dst);
        return !(upload?driver->memcpyHtoD(address,src,size):driver->memcpyDtoH(src,address,size));
    };
    const bool ok=copy(user.getPositionInvMasses(),data.position,sizeof(data.position)) &&
                  copy(user.getVelocities(),data.velocity,sizeof(data.velocity)) &&
                  copy(user.getPhases(),data.phase,sizeof(data.phase));
    ctx.releaseContext();
    return ok;
}
#else
using Context=PxVulkanContext;
struct Transfer
{
    VkDevice device;
    VkCommandPool pool=VK_NULL_HANDLE;
    VkFence fence=VK_NULL_HANDLE;
    VkBuffer staging=VK_NULL_HANDLE;
    VkDeviceMemory memory=VK_NULL_HANDLE;
    ~Transfer()
    {
        vkDestroyCommandPool(device,pool,nullptr);
        vkDestroyFence(device,fence,nullptr);
        vkDestroyBuffer(device,staging,nullptr);
        vkFreeMemory(device,memory,nullptr);
    }
};

static bool allocateReadback(Context& ctx,Transfer& temp,VkDeviceSize bytes)
{
    const auto gpu=PxGetVulkanDevice(ctx);
    const VkDevice device=gpu.device;
    VkBufferCreateInfo buf={};
    buf.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buf.size=bytes;
    buf.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if(vkCreateBuffer(device,&buf,nullptr,&temp.staging)!=VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device,temp.staging,&req);
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(gpu.physicalDevice,&props);
    const VkMemoryPropertyFlags flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryAllocateInfo info={};
    info.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    info.allocationSize=req.size;
    for(;info.memoryTypeIndex<props.memoryTypeCount;++info.memoryTypeIndex)
    {
        const auto i=info.memoryTypeIndex;
        if((req.memoryTypeBits&(1u<<i)) && (props.memoryTypes[i].propertyFlags&flags)==flags) break;
    }
    if(info.memoryTypeIndex==props.memoryTypeCount ||
       vkAllocateMemory(device,&info,nullptr,&temp.memory)!=VK_SUCCESS ||
       vkBindBufferMemory(device,temp.staging,temp.memory,0)!=VK_SUCCESS) return false;
    return true;
}

template<class User>
static bool transfer(Context& ctx,User& user,Particles& data,bool upload,PxU32 diffuse=0,
                     PxVec4* positions=nullptr,PxVec4* velocities=nullptr)
{
    const auto views=user.getVulkanViews();
    const auto gpu=PxGetVulkanDevice(ctx);
    const VkDevice device=gpu.device;
    Transfer temp{device};
    VkCommandPoolCreateInfo pool={};
    pool.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool.queueFamilyIndex=gpu.queueFamily;
    VkFenceCreateInfo fence={};
    fence.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkMemoryRequirements viewRequirements={};
    vkGetBufferMemoryRequirements(device,views.positionInvMass,&viewRequirements);
    if(viewRequirements.size<(count+1)*sizeof(PxVec4) || !views.velocity || !views.phase) return false;
    if(views.context!=&ctx || vkCreateCommandPool(device,&pool,nullptr,&temp.pool)!=VK_SUCCESS ||
       vkCreateFence(device,&fence,nullptr,&temp.fence)!=VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo alloc={};
    alloc.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc.commandPool=temp.pool;
    alloc.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount=1;
    VkCommandBuffer cmd;
    VkCommandBufferBeginInfo begin={};
    begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if(vkAllocateCommandBuffers(device,&alloc,&cmd)!=VK_SUCCESS || vkBeginCommandBuffer(cmd,&begin)!=VK_SUCCESS) return false;
    const VkDeviceSize bytes=sizeof(data)+32ull*diffuse;
    if(diffuse && (upload || !positions || !velocities || !views.diffusePositionLife || !views.diffuseVelocity)) return false;
    if(!upload && !allocateReadback(ctx,temp,bytes)) return false;
    auto copy=[&](VkBuffer buffer,const void* values,VkDeviceSize size,VkDeviceSize offset) {
        if(upload)
        {
            // vkCmdUpdateBuffer accepts at most 64 KiB per command.
            const auto* src=static_cast<const PxU8*>(values);
            constexpr VkDeviceSize limit=65536;
            for(VkDeviceSize at=0;at<size;at+=limit)
                vkCmdUpdateBuffer(cmd,buffer,at,PxMin(limit,size-at),src+at);
        }
        else
        {
            const VkBufferCopy region={0,offset,size};
            vkCmdCopyBuffer(cmd,buffer,temp.staging,1,&region);
        }
    };
    copy(views.positionInvMass,data.position,sizeof(data.position),offsetof(Particles,position));
    copy(views.velocity,data.velocity,sizeof(data.velocity),offsetof(Particles,velocity));
    copy(views.phase,data.phase,sizeof(data.phase),offsetof(Particles,phase));
    if(diffuse)
    {
        copy(views.diffusePositionLife,positions,16ull*diffuse,sizeof(data));
        copy(views.diffuseVelocity,velocities,16ull*diffuse,sizeof(data)+16ull*diffuse);
    }
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask=upload?VK_ACCESS_MEMORY_READ_BIT:VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,
        upload?VK_PIPELINE_STAGE_ALL_COMMANDS_BIT:VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);
    VkSubmitInfo submit={};
    submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount=1;
    submit.pCommandBuffers=&cmd;
    if(vkEndCommandBuffer(cmd)!=VK_SUCCESS || PxSubmitVulkan(ctx,submit,temp.fence)!=VK_SUCCESS ||
       vkWaitForFences(device,1,&temp.fence,VK_TRUE,UINT64_MAX)!=VK_SUCCESS) return false;
    if(!upload)
    {
        void* mapped=nullptr;
        if(vkMapMemory(device,temp.memory,0,bytes,0,&mapped)!=VK_SUCCESS) return false;
        PxMemCopy(&data,mapped,sizeof(data));
        if(diffuse)
        {
            const auto* src=static_cast<const PxU8*>(mapped)+sizeof(data);
            PxMemCopy(positions,src,16ull*diffuse);
            PxMemCopy(velocities,src+16ull*diffuse,16ull*diffuse);
        }
        vkUnmapMemory(device,temp.memory);
    }
    return true;
}
#endif
