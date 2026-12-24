// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanDevice.h"

namespace physx
{
// Vulkan equivalent of PxArrayConverter. One immutable binding per set of
// renderer buffers. Retains the context. The caller owns all three buffers.
class PxVulkanArrayConverter
{
public:
    // Record outside a render pass on the context's queue family. Writes
    // length pairs of tightly packed PxVec3 (position.xyz, normal.xyz).
    // Leaves the remaining bytes untouched. Zero length is a no-op.
    // Returns false without recording on null commands or excess length.
    // Changes compute pipeline, set 0 and push constants. The caller supplies
    // dependencies from input producers and to output consumers, and orders
    // accesses on reuse. No queue submission or host wait is performed here.
    virtual bool interleaveGpuBuffers(VkCommandBuffer commands, PxU32 length) const = 0;
    // Release only after all recorded uses have completed.
    virtual void release() = 0;
protected:
    virtual ~PxVulkanArrayConverter() {}
};

// Supply STORAGE_BUFFER views on the same device with explicit byte ranges
// (no VK_WHOLE_SIZE) and four-byte aligned offsets. Inputs contain capacity
// PxVec4 each. Output holds 2*capacity PxVec3 and must not alias either input,
// including through different buffer handles. Keep buffers bound and alive
// through release. Returns null for invalid sizes or failed setup.
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanArrayConverter* PxCreateVulkanArrayConverter(
    PxVulkanContext& context, VkDescriptorBufferInfo vertices, VkDescriptorBufferInfo normals,
    VkDescriptorBufferInfo output, PxU32 capacity);
}
