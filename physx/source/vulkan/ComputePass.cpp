// SPDX-License-Identifier: Apache-2.0
#include "ComputePass.h"
#include "SubmissionWait.h"
#include <chrono>
#include <cstring>

namespace physx { namespace vk {
ComputePass::~ComputePass()
{
    // The owning pass has already retired all commands. Only immutable
    // shared programs are used as keys. A null key identifies plain command
    // buffers such as the submission used by a composite pass.
    if(ctx.reuse && ctx.retainCommands(pool,cmd,fence,sharedProgram ? pipeline : VK_NULL_HANDLE))
    {
        pool=VK_NULL_HANDLE;
        cmd=VK_NULL_HANDLE;
        fence=VK_NULL_HANDLE;
    }
    if(!sharedProgram && pipeline) vkDestroyPipeline(device, pipeline, NULL);
    if(!sharedProgram && pipelineLayout) vkDestroyPipelineLayout(device, pipelineLayout, NULL);
    if(descriptors) vkDestroyDescriptorPool(device, descriptors, NULL);
    if(!sharedLayout && layout) vkDestroyDescriptorSetLayout(device, layout, NULL);
    if(pool) vkDestroyCommandPool(device, pool, NULL);
    if(fence) vkDestroyFence(device, fence, NULL);
    if(timer) vkDestroyQueryPool(device,timer,NULL);
    ctx.release();
}

bool ComputePass::create(const PxU32* shaderCode, size_t bytes, PxU32 paramsSize, PxU32 numBuffers,VkDescriptorSet* alternate,
                         PxU32 alternateCount)
{
    if(!shaderCode || !bytes || bytes%4 || bytes>PX_MAX_U32) return false;
    if((alternate && alternateCount>=PX_MAX_U32/4) || !numBuffers || numBuffers>4 || paramsSize>ctx.properties.limits.maxPushConstantsSize) return false;
    // A later pass in a composite setup can fail. A retry must leave the
    // old pass and all its alternate bindings usable until fully replaced.
    ComputePass next(ctx);
    PxArray<VkDescriptorSet> sets;
    if(alternate && alternateCount && !sets.resize(alternateCount)) return false;
    if(!next.build(shaderCode,bytes,paramsSize,numBuffers,sets.begin(),alternate ? alternateCount : 0)) return false;
    PxSwap(static_cast<ComputeHandles&>(*this),static_cast<ComputeHandles&>(next));
    for(PxU32 i=0;i<sets.size();++i) alternate[i]=sets[i];
    return true;
}

bool ComputePass::createCommands()
{
    ComputePass next(ctx);
    if(!next.allocateCommands()) return false;
    PxSwap(static_cast<ComputeHandles&>(*this),static_cast<ComputeHandles&>(next));
    return true;
}

bool ComputePass::allocateCommands()
{
    if(ctx.reuse && ctx.takeCommands(pool,cmd,fence,sharedProgram ? pipeline : VK_NULL_HANDLE))
        return true;
    VkCommandPoolCreateInfo cp = {};
    cp.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp.queueFamilyIndex = ctx.family;
    if(!checkedOutput(vkCreateCommandPool(device,&cp,NULL,&pool),pool, "create command pool")) return false;
    VkCommandBufferAllocateInfo ca = {};
    ca.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ca.commandPool = pool;
    ca.commandBufferCount = 1;
    if(!check(vkAllocateCommandBuffers(device,&ca,&cmd), "allocate command buffer")) return false;
    VkFenceCreateInfo fi = {};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if(!checkedOutput(vkCreateFence(device,&fi,NULL,&fence),fence, "create completion fence")) return false;

    return true;
}

bool ComputePass::build(const PxU32* shaderCode,size_t bytes,PxU32 paramsSize,PxU32 numBuffers,
                        VkDescriptorSet* alternate,PxU32 alternateCount)
{
    // All passes use one set of consecutive storage bindings and "main".
    // These fields and the full SPIR-V identify a compatible pipeline,
    // even when a client supplies transient code or reloads a module.
    using Program=Context::Program;
    auto findLocked=[&]() -> Program*
    {
        for(Program* item=ctx.programs;item;item=item->next)
            if(item->params==paramsSize && item->buffers==numBuffers && item->code.size()==bytes/4 &&
               std::memcmp(item->code.begin(),shaderCode,bytes)==0) return item;
        return nullptr;
    };
    {
        PxMutex::ScopedLock guard(ctx.programLock);
        if(Program* found=findLocked())
        {
            pipelineLayout=found->layout;
            pipeline=found->pipeline;
            sharedProgram=true;
            layout=found->descriptors;
            sharedLayout=true;
        }
    }
    if(!allocateCommands()) return false;
    if(!sharedLayout)
    {
        VkDescriptorSetLayoutBinding bindings[4] = {};
        for(PxU32 i=0; i<numBuffers; ++i)
            bindings[i] = {i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,NULL};
        VkDescriptorSetLayoutCreateInfo li = {};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount = numBuffers;
        li.pBindings = bindings;
        if(!checkedOutput(vkCreateDescriptorSetLayout(device,&li,NULL,&layout),layout, "create descriptor layout")) return false;
    }
    const PxU32 sets=alternate ? 1u+alternateCount : 1u;
    VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,numBuffers*sets};
    VkDescriptorPoolCreateInfo pi = {};
    pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pi.poolSizeCount = 1;
    pi.maxSets = sets;
    pi.pPoolSizes = &size;
    if(!checkedOutput(vkCreateDescriptorPool(device,&pi,NULL,&descriptors),descriptors, "create descriptor pool")) return false;
    VkDescriptorSetAllocateInfo ai = {};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = descriptors;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    if(!check(vkAllocateDescriptorSets(device,&ai,&set), "allocate descriptor set")) return false;
    for(PxU32 i=1;i<sets;++i)
        if(!check(vkAllocateDescriptorSets(device,&ai,alternate+i-1), "allocate alternate descriptor set")) return false;
    if(sharedProgram) return true;
    // Compile outside the lock. Never hold it during Vulkan calls, PhysX
    // allocations, or error callbacks. A racing miss is resolved below.
    VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT,0,paramsSize};
    VkPipelineLayoutCreateInfo pl = {};
    pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl.setLayoutCount = pl.pushConstantRangeCount = 1;
    pl.pSetLayouts = &layout;
    pl.pPushConstantRanges = &push;
    if(!checkedOutput(vkCreatePipelineLayout(device,&pl,NULL,&pipelineLayout),pipelineLayout, "create pipeline layout")) return false;
    VkShaderModuleCreateInfo sm = {};
    sm.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm.codeSize = bytes;
    sm.pCode = shaderCode;
    VkShaderModule module;
    if(!check(vkCreateShaderModule(device,&sm,NULL,&module), "create compute shader")) return false;
    VkComputePipelineCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.layout = pipelineLayout;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    VkResult rc = vkCreateComputePipelines(device,ctx.pipelineCache,1,&ci,NULL,&pipeline);
    vkDestroyShaderModule(device,module,NULL);
    if(!checkedOutput(rc,pipeline,"create compute pipeline")) return false;
    Program* item=PX_NEW(Program)();
    if(!item) return false;
    if(!item->code.resize(PxU32(bytes/4)))
    {
        PX_DELETE(item);
        return false;
    }
    std::memcpy(item->code.begin(),shaderCode,bytes);
    item->descriptors=layout;
    item->layout=pipelineLayout;
    item->pipeline=pipeline;
    item->params=paramsSize;
    item->buffers=numBuffers;
    {
        PxMutex::ScopedLock guard(ctx.programLock);
        if(Program* found=findLocked())
        {
            pipelineLayout=found->layout;
            pipeline=found->pipeline;
        }
        else
        {
            item->next=ctx.programs;
            ctx.programs=item;
            sharedLayout=true;
            item=nullptr;
        }
        sharedProgram=true;
    }
    if(item)
    {
        // On a racing miss this pass's identical layout is still owned
        // locally until its private descriptor pool has been destroyed.
        vkDestroyPipeline(device,item->pipeline,nullptr);
        vkDestroyPipelineLayout(device,item->layout,nullptr);
        PX_DELETE(item);
    }
    return true;
}

bool ComputePass::begin()
{
    if(!pool || !cmd) return false;
    VkCommandBufferBeginInfo bi = {};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if(!check(vkResetCommandPool(device,pool,0), "reset command pool") ||
       !check(vkBeginCommandBuffer(cmd,&bi), "start recording")) return false;
    timed=false;
    if(ctx.profiling && ctx.capabilities.timestampValidBits)
    {
        if(!timer)
        {
            VkQueryPoolCreateInfo info={};
            info.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            info.queryType=VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount=2;
            if(vkCreateQueryPool(device,&info,nullptr,&timer)!=VK_SUCCESS) timer=VK_NULL_HANDLE;
        }
        if(timer)
        {
            vkCmdResetQueryPool(cmd,timer,0,2);
            vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,timer,0);
            timed=true;
        }
    }
    return true;
}

bool ComputePass::finish()
{
    if(!cmd || !fence) return false;
    // Synchronous owners can publish several reports from one submission
    // (e.g. cloth bounds and volume contact counts). A fence orders the
    // host read but does not make those device writes visible to the host.
    // Cover both transfer and shader writes, including callback commands.
    VkMemoryBarrier readback={};
    readback.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    readback.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    readback.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                         0,1,&readback,0,nullptr,0,nullptr);
    if(timed) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timer,1);
    if(!check(vkEndCommandBuffer(cmd), "end recording") ||
       !check(vkResetFences(device,1,&fence), "reset fence") || !ctx.submit(cmd,fence)) return false;
    if(!ctx.profiling)
        return waitForSubmission(device,fence,"wait for compute");

    using namespace std::chrono;
    const auto start=steady_clock::now();
    if(!waitForSubmission(device,fence,"wait for compute")) return false;
    const auto elapsed=duration_cast<nanoseconds>(steady_clock::now()-start).count();
    PxU64 ticks[2]={};
    const bool measured=timed && vkGetQueryPoolResults(device,timer,0,2,sizeof(ticks),ticks,
                                                       sizeof(PxU64),VK_QUERY_RESULT_64_BIT)==VK_SUCCESS;
    PxMutex::ScopedLock guard(ctx.statsLock);
    ++ctx.stats.submissions;
    ctx.stats.waitNanoseconds+=PxU64(elapsed);
    if(measured)
    {
        const PxU32 bits=ctx.capabilities.timestampValidBits;
        const PxU64 mask=UINT64_MAX>>(64-bits);
        ctx.intervals[ctx.stats.timedSubmissions%ctx.intervalCount]={ticks[0]&mask,ticks[1]&mask};
        ++ctx.stats.timedSubmissions;
        ctx.stats.gpuNanoseconds+=PxU64(double((ticks[1]-ticks[0])&mask)*ctx.capabilities.timestampPeriod+.5);
    }
    return true;
}


void ComputePass::updateBindings(const Buffer* const* buffers, PxU32 numBuffers,VkDescriptorSet destination)
{
    PX_ASSERT(numBuffers <= 4);
    VkDescriptorBufferInfo infos[4] = {};
    VkWriteDescriptorSet writes[4] = {};
    for(PxU32 i=0; i<numBuffers; ++i)
    {
        infos[i] = {buffers[i]->handle,0,buffers[i]->size};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = destination ? destination : set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device,numBuffers,writes,0,NULL);
}

void ComputePass::bind(VkCommandBuffer target,VkDescriptorSet selected)
{
    vkCmdBindPipeline(target,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
    vkCmdBindDescriptorSets(target,VK_PIPELINE_BIND_POINT_COMPUTE,pipelineLayout,0,1,selected ? &selected : &set,0,NULL);
}
} }
