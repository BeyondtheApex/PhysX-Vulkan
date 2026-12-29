// SPDX-License-Identifier: Apache-2.0
// Test-only runner for a pair of four-binding particle compute pipelines.
// Each pipeline owns binding 3. Projection can also update binding 2.
#pragma once
#include "RegressionDevice.h"
#include "extensions/PxDefaultAllocator.h"
#include "foundation/PxErrorCallback.h"
#include "foundation/PxPhysicsVersion.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace particleCompare {
struct Errors : physx::PxErrorCallback {
    bool failed=false;
    void reportError(physx::PxErrorCode::Enum,const char* text,const char*,int) override {
        std::fprintf(stderr,"%s\n",text);
        failed=true;
    }
};
inline Errors errors;
inline void check(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}
inline void vk(VkResult result,const char* message) {
    check(result==VK_SUCCESS,message);
}
struct TestDevice {
    physx::PxDefaultAllocator alloc;
    physx::PxFoundation* foundation=nullptr;
    physx::PxVulkanContext* ctx=nullptr;
    physx::PxVulkanDevice borrowed{};
    VkQueue queue{};
    void init() {
        foundation=PxCreateFoundation(PX_PHYSICS_VERSION,alloc,errors);
        check(foundation!=nullptr,"foundation");
        regressionDevice::config.enableValidation=true;
        ctx=physx::PxCreateVulkanContext(*foundation,regressionDevice::config);
        check(ctx!=nullptr,"context");
        regressionDevice::report(*ctx);
        borrowed=physx::PxGetVulkanDevice(*ctx);
        vkGetDeviceQueue(borrowed.device,borrowed.queueFamily,0,&queue);
    }
    ~TestDevice(){
        if(ctx)ctx->release();
        if(foundation)foundation->release();
    }
};
using U=uint32_t;
using Words=std::vector<U>;
constexpr U guard=0x654321AB;
template<class Push,bool privateContacts=false> struct Compare {
    static constexpr U streams=privateContacts?6u:5u;
    TestDevice host;
    physx::PxVulkanDevice& d=host.borrowed;
    VkDevice dev{};
    VkBuffer buf[streams]{};
    VkDeviceMemory mem[streams]{};
    U* ptr[streams]{};
    VkDescriptorSetLayout setLayout{};
    VkPipelineLayout layout{};
    VkDescriptorSet sets[2]{};
    VkDescriptorPool pool{};
    VkCommandPool cmdPool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkPipeline pipe[2]{};
    void init(const char* base,const char* test) {
        host.init();
        dev=d.device;
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.queueFamilyIndex=d.queueFamily;
        vk(vkCreateCommandPool(dev,&cp,0,&cmdPool),"cmd pool");
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool=cmdPool;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=1;
        vk(vkAllocateCommandBuffers(dev,&ca,&cmd),"cmd");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vk(vkCreateFence(dev,&fi,0,&fence),"fence");
        VkDescriptorSetLayoutBinding bindings[4]{};
        for(U i=0;i<4;i++)bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount=4;ci.pBindings=bindings;
        vk(vkCreateDescriptorSetLayout(dev,&ci,0,&setLayout),"set layout");
        VkDescriptorPoolSize sizes{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,8};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.poolSizeCount=1;pi.pPoolSizes=&sizes;pi.maxSets=2;
        vk(vkCreateDescriptorPool(dev,&pi,0,&pool),"descriptor pool");
        VkDescriptorSetLayout layouts[2]={setLayout,setLayout};
        VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        sa.descriptorPool=pool;sa.descriptorSetCount=2;sa.pSetLayouts=layouts;
        vk(vkAllocateDescriptorSets(dev,&sa,sets),"descriptor sets");
        VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push)};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.pSetLayouts=&setLayout;li.setLayoutCount=1;li.pPushConstantRanges=&pc;li.pushConstantRangeCount=1;
        vk(vkCreatePipelineLayout(dev,&li,0,&layout),"pipeline layout");
        for(U i=0;i<2;i++){
            std::ifstream file(i?test:base,std::ios::binary|std::ios::ate);
            check(file.good(),"missing spir-v");
            std::streamoff size=file.tellg();
            check(size>0 && size%4==0,"spir-v alignment");
            Words code(size/4);
            file.seekg(0);
            file.read(reinterpret_cast<char*>(code.data()),size);
            VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            si.codeSize=size;si.pCode=code.data();
            VkShaderModule module{};
            vk(vkCreateShaderModule(dev,&si,0,&module),"shader");
            VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pci.layout=layout;pci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pci.stage.module=module;pci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;pci.stage.pName="main";
            auto r=vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pci,0,&pipe[i]);
            vkDestroyShaderModule(dev,module,0);
            vk(r,"compute pipeline");
        }
        VkPhysicalDeviceMemoryProperties heap{};
        vkGetPhysicalDeviceMemoryProperties(d.physicalDevice,&heap);
        for(U i=0;i<streams;i++){
            VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bc.size=Push::bytes(i);bc.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            vk(vkCreateBuffer(dev,&bc,0,&buf[i]),"new buffer");
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(dev,buf[i],&req);
            VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ma.allocationSize=req.size;ma.memoryTypeIndex=~0u;
            const U required=VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            for(U t=0;t<heap.memoryTypeCount;t++){
                if((req.memoryTypeBits&(1u<<t))==0)continue;
                const auto flags=heap.memoryTypes[t].propertyFlags;
                if((flags&required)!=required)continue;
                ma.memoryTypeIndex=t;
                if((flags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)!=0)break;
            }
            check(ma.memoryTypeIndex!=~0u,"map memory");
            if(!i)std::printf("allocation flags=%#x\n",heap.memoryTypes[ma.memoryTypeIndex].propertyFlags);
            vk(vkAllocateMemory(dev,&ma,0,&mem[i]),"allocate");
            vk(vkBindBufferMemory(dev,buf[i],mem[i],0),"bind");
            void* data=nullptr;
            vk(vkMapMemory(dev,mem[i],0,VK_WHOLE_SIZE,0,&data),"mapped");
            ptr[i]=static_cast<U*>(data);
        }
    }
    void compare(const Push& p,const Words (&w)[4]) {
        for(U i=0;i<streams;i++){
            const auto& data=w[i==5?2u:std::min(i,3u)];
            check(data.size()*4<=Push::bytes(i),"test too large");
            std::memcpy(ptr[i],data.data(),4*data.size());
        }
        for(U k=0;k<2;k++)for(U i=0;i<4;i++){
            U index=i==3?3+k:i;
            if constexpr(privateContacts)
            {
                if(i==2 && k==1) index=5;
            }
            VkDescriptorBufferInfo binding{buf[index],0,4*w[i].size()};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstBinding=i;write.dstSet=sets[k];write.descriptorCount=1;
            write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;write.pBufferInfo=&binding;
            vkUpdateDescriptorSets(dev,1,&write,0,0);
        }
        vk(vkResetCommandPool(dev,cmdPool,0),"cmd reset");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vk(vkBeginCommandBuffer(cmd,&begin),"begin");
        for(U k=0;k<2;k++) {
            vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe[k]);
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&sets[k],0,0);
            p.dispatch(cmd,layout,k);
        }
        VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        bar.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        bar.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&bar,0,0,0,0);
        vk(vkEndCommandBuffer(cmd),"end");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount=1;submit.pCommandBuffers=&cmd;
        vk(vkQueueSubmit(host.queue,1,&submit,fence),"submit");
        vk(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"wait");
        vk(vkResetFences(dev,1,&fence),"reset");
    }
    ~Compare(){
        if(!dev)return;
        vkDeviceWaitIdle(dev);
        for(U i=0;i<streams;i++){
            if(ptr[i])vkUnmapMemory(dev,mem[i]);
            vkDestroyBuffer(dev,buf[i],0);vkFreeMemory(dev,mem[i],0);
        }
        for(auto pipeline:pipe)vkDestroyPipeline(dev,pipeline,0);
        vkDestroyPipelineLayout(dev,layout,0);
        vkDestroyDescriptorPool(dev,pool,0);vkDestroyDescriptorSetLayout(dev,setLayout,0);
        vkDestroyFence(dev,fence,0);vkDestroyCommandPool(dev,cmdPool,0);
    }
};
} // namespace particleCompare
