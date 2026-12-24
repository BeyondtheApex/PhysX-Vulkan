// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Context.h"

namespace physx { namespace vk {

struct ComputeHandles
{
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool timer = VK_NULL_HANDLE;
    bool timed = false;
    bool sharedProgram = false;
    bool sharedLayout = false;
    VkDescriptorPool descriptors = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

// One queue submission stream per owner. Independent owners may share a device.
class ComputePass : public ComputeHandles
{
    PX_NOCOPY(ComputePass)
    bool allocateCommands();
    bool build(const PxU32*,size_t,PxU32,PxU32,VkDescriptorSet*,PxU32);
public:
    Context& ctx;
    VkDevice device;
    explicit ComputePass(Context& context) : ctx(context), device(ctx.device) { ctx.acquireReference(); }
    ~ComputePass();
    bool createCommands();
    bool create(const PxU32* code, size_t bytes, PxU32 paramsSize, PxU32 numBuffers,VkDescriptorSet* alternate=nullptr,
                PxU32 alternateCount=1);
    void updateBindings(const Buffer* const* buffers, PxU32 numBuffers,VkDescriptorSet destination=VK_NULL_HANDLE);
    bool begin();
    void bind(VkCommandBuffer target,VkDescriptorSet selected=VK_NULL_HANDLE);
    void bind() { bind(cmd); }
    bool finish();
};
} }
