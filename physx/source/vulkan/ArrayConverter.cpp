// SPDX-License-Identifier: Apache-2.0
#include "PxVulkanArrayConverter.h"
#include "ComputePass.h"

namespace physx
{
namespace
{
struct Chunk
{
    PxU32 offset[3];
    PxU32 count;
};

bool overlaps(const VkDescriptorBufferInfo& a, const VkDescriptorBufferInfo& b)
{
    return a.buffer == b.buffer && a.offset < b.offset + b.range && b.offset < a.offset + a.range;
}

class ArrayConverter final : public PxVulkanArrayConverter, public PxUserAllocated
{
    vk::ComputePass pass;
    PxArray<VkDescriptorSet> sets;
    PxArray<Chunk> chunks;
    PxU32 capacity;
public:
    ArrayConverter(vk::Context& ctx, PxU32 size) : pass(ctx), capacity(size) {}

    bool init(VkDescriptorBufferInfo* views)
    {
        static const PxU32 code[] = {
#include "ArrayConverter.inl"
        };
        const auto& limits = pass.ctx.properties.limits;
        const VkDeviceSize alignment = PxMax<VkDeviceSize>(4, limits.minStorageBufferOffsetAlignment);
        const VkDeviceSize stride[] = {16, 16, 24};
        for(PxU32 i = 0; i < 3; ++i)
        {
            auto& view = views[i];
            const VkDeviceSize used = stride[i] * capacity;
            if(!view.buffer || (view.offset & 3) || view.range < used || view.range == VK_WHOLE_SIZE ||
               view.offset > UINT64_MAX - view.range) return false;
            view.range = used;
        }
        if(overlaps(views[0], views[2]) || overlaps(views[1], views[2])) return false;

        // Bind aligned windows even for suballocated views or buffers larger
        // than maxStorageBufferRange. Each window fits a single X dispatch.
        const VkDeviceSize limit = limits.maxStorageBufferRange;
        if(limit < alignment + 24) return false;
        const PxU32 perChunk = PxU32(PxMin<VkDeviceSize>((limit - alignment) / 24,
                                                       VkDeviceSize(limits.maxComputeWorkGroupCount[0]) * 128));
        const PxU32 n = 1 + (capacity - 1) / perChunk;
        if(!chunks.resize(n) || !sets.resize(n) ||
           !pass.create(code, sizeof(code), sizeof(Chunk), 3, sets.begin(), n - 1)) return false;
        sets[n - 1] = pass.set;
        for(PxU32 c = 0; c < n; ++c)
        {
            Chunk& chunk = chunks[c];
            const PxU32 first = c * perChunk;
            chunk.count = PxMin(capacity - first, perChunk);
            VkDescriptorBufferInfo infos[3] = {};
            VkWriteDescriptorSet writes[3] = {};
            for(PxU32 i = 0; i < 3; ++i)
            {
                const VkDeviceSize start = views[i].offset + first * stride[i];
                const VkDeviceSize prefix = start % alignment;
                chunk.offset[i] = PxU32(prefix / 4);
                infos[i] = {views[i].buffer, start - prefix, prefix + chunk.count * stride[i]};
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = sets[c];
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo = &infos[i];
            }
            vkUpdateDescriptorSets(pass.device, 3, writes, 0, nullptr);
        }
        return true;
    }

    bool interleaveGpuBuffers(VkCommandBuffer cmd, PxU32 length) const override
    {
        if(!cmd || length > capacity) return false;
        if(!length) return true;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
        for(PxU32 i = 0; length; ++i)
        {
            Chunk chunk = chunks[i];
            chunk.count = PxMin(chunk.count, length);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipelineLayout, 0, 1, &sets[i], 0, nullptr);
            vkCmdPushConstants(cmd, pass.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(chunk), &chunk);
            vkCmdDispatch(cmd, (chunk.count + 127) / 128, 1, 1);
            length -= chunk.count;
        }
        return true;
    }
    void release() override { PX_DELETE_THIS; }
};
}

PxVulkanArrayConverter* PxCreateVulkanArrayConverter(PxVulkanContext& context, VkDescriptorBufferInfo vertices,
    VkDescriptorBufferInfo normals, VkDescriptorBufferInfo output, PxU32 capacity)
{
    if(!capacity) return nullptr;
    VkDescriptorBufferInfo views[] = {vertices, normals, output};
    ArrayConverter* converter = PX_NEW(ArrayConverter)(static_cast<vk::Context&>(context), capacity);
    if(converter && !converter->init(views))
    {
        converter->release();
        return nullptr;
    }
    return converter;
}
}
