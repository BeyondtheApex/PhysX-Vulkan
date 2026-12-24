// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <gpu/PxPhysicsGpu.h>
#include <extensions/PxCudaHelpersExt.h>
#include <PxArrayConverter.h>
#else
#include <PxVulkanArrayConverter.h>
#include "RegressionDevice.h"
#include "RegressionAllocation.h"
#include "InstalledClient/RendererDevice.h"
#endif
#include <cstdio>
#include <cstring>
#include <vector>

using namespace physx;
namespace
{
constexpr PxU32 vertexCount = 65539, guard = 0xcdcdcdcd;
constexpr PxU32 lengths[] = {1, 127, 128, 129, 1025, vertexCount};
constexpr PxU32 vertexStart = 4, normalStart = vertexStart + 4*vertexCount + 4, outputStart = normalStart + 4*vertexCount + 3, words = outputStart + 6*vertexCount + 9;

void prepare(PxU32* data)
{
    // Include both zero signs, NaN payloads and FP32 denormals.
    for(PxU32 i = 0; i < outputStart; ++i) data[i] = (i * 0x9e3779b9u) ^ (i >> 1);
    data[vertexStart] = 0; data[vertexStart+1] = 0x80000000; data[vertexStart+2] = 1;
    data[normalStart] = 0x7fc00123; data[normalStart+1] = 0xff800000; data[normalStart+2] = 0x7f800000;
    for(PxU32 i = outputStart; i < words; ++i) data[i] = guard;
}

bool verify(const PxU32* data, PxU32 length)
{
    for(PxU32 i = 0; i < 6*length; ++i)
    {
        const PxU32 source = (i%6 < 3 ? vertexStart : normalStart) + 4*(i/6) + i%3;
        if(data[outputStart+i] != data[source]) return false;
    }
    for(PxU32 i = outputStart+6*length; i < words; ++i) if(data[i] != guard) return false;
    return true;
}

#ifdef TEST_CUDA
bool capture(PxCudaContextManager& ctx, FILE* file)
{
    using C = Ext::PxCudaHelpersExt;
    auto* gpu = PxGetPhysicsGpu();
    if(!gpu) return false;
    auto* converter = gpu->createArrayConverter(&ctx);
    if(!converter) return false;
    auto* device = C::allocDeviceBuffer<PxU32>(ctx, words);
    std::vector<PxU32> data(words);
    bool ok = device != nullptr;
    for(PxU32 length : lengths)
    {
        if(!ok) break;
        prepare(data.data());
        C::copyHToD(ctx, device, data.data(), words);
        {
            PxScopedCudaLock lock(ctx);
            converter->interleaveGpuBuffers(reinterpret_cast<PxVec4*>(device+vertexStart),
                reinterpret_cast<PxVec4*>(device+normalStart), length, reinterpret_cast<PxVec3*>(device+outputStart), nullptr);
            ok = ctx.getCudaContext()->streamSynchronize(nullptr) == 0;
        }
        C::copyDToH(ctx, data.data(), device, words);
        ok = ok && verify(data.data(), length) && std::fwrite(data.data()+outputStart, 24, length, file) == length;
    }
    if(device) C::freeDeviceBuffer(ctx, device);
    delete converter;
    return ok;
}
#else
struct Commands
{
    VkDevice device;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    PxVulkanArrayConverter* converter = nullptr;
    ~Commands()
    {
        vkDestroyCommandPool(device, pool, nullptr);
        vkDestroyFence(device, fence, nullptr);
        if(converter) converter->release();
    }
};

bool replay(PxVulkanContext& ctx, FILE* file)
{
    const auto gpu = PxGetVulkanDevice(ctx);
    RegressionAllocation memory;
    if(!memory.init(gpu, 4*words, true)) return false;
    VkDescriptorBufferInfo a = {memory.buffer, 4*vertexStart, 16*vertexCount};
    VkDescriptorBufferInfo b = {memory.buffer, 4*normalStart, 16*vertexCount};
    VkDescriptorBufferInfo c = {memory.buffer, 4*outputStart, 24*vertexCount};
    auto reject = [&](VkDeviceSize offset, VkDeviceSize range) {
        auto* result = PxCreateVulkanArrayConverter(ctx, a, b, {memory.buffer, offset, range}, vertexCount);
        if(result) result->release();
        return !result;
    };
    if(!reject(c.offset, c.range-1) || !reject(c.offset+1, c.range) || !reject(b.offset, c.range) ||
       !reject(a.offset, c.range) || !reject(UINT64_MAX-3, c.range) || !reject(c.offset, VK_WHOLE_SIZE)) return false;
    Commands state{gpu.device};
    state.converter = PxCreateVulkanArrayConverter(ctx, a, b, c, vertexCount);
    if(!state.converter || state.converter->interleaveGpuBuffers(VK_NULL_HANDLE, 1)) return false;
    VkCommandPoolCreateInfo pool = {};
    pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool.queueFamilyIndex = gpu.queueFamily;
    VkFenceCreateInfo fence = {};
    fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if(vkCreateCommandPool(gpu.device, &pool, nullptr, &state.pool) ||
       vkCreateFence(gpu.device, &fence, nullptr, &state.fence)) return false;
    VkCommandBufferAllocateInfo alloc = {};
    alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc.commandPool = state.pool;
    alloc.commandBufferCount = 1;
    VkCommandBuffer cmd;
    if(vkAllocateCommandBuffers(gpu.device, &alloc, &cmd)) return false;
    auto* data = static_cast<PxU32*>(memory.mapped);
    std::vector<PxU32> expected(words);
    for(PxU32 length : lengths)
    {
        prepare(expected.data());
        std::memcpy(data, expected.data(), 4*words);
        VkCommandBufferBeginInfo begin = {};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if(vkResetCommandPool(gpu.device, state.pool, 0) || vkBeginCommandBuffer(cmd, &begin) ||
           state.converter->interleaveGpuBuffers(cmd, vertexCount+1) ||
           !state.converter->interleaveGpuBuffers(cmd, 0) ||
           !state.converter->interleaveGpuBuffers(cmd, length)) return false;
        VkMemoryBarrier host = {};
        host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &host, 0, nullptr, 0, nullptr);
        VkSubmitInfo submit = {};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        if(vkEndCommandBuffer(cmd) || vkResetFences(gpu.device, 1, &state.fence) ||
           PxSubmitVulkan(ctx, submit, state.fence) ||
           vkWaitForFences(gpu.device, 1, &state.fence, VK_TRUE, UINT64_MAX)) return false;
        if(!verify(data, length) || std::fread(expected.data()+outputStart, 24, length, file) != length ||
           std::memcmp(expected.data(), data, 4*words)) return false;
    }
    return std::fgetc(file) == EOF && !std::ferror(file);
}
#endif
}

int main(int argc, char** argv)
{
#ifdef TEST_CUDA
    if(argc != 2) return 1;
    constexpr auto mode = "wb";
#else
    if(!regressionDevice::parse(argc, argv, 2)) return 1;
    constexpr auto mode = "rb";
#endif
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback error;
    auto* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, error);
    if(!foundation) return 1;
    FILE* file = nullptr;
    bool ok = !fopen_s(&file, argv[1], mode);
#ifdef TEST_CUDA
    struct Hook final : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } hook;
    PxSetPhysXGpuLoadHook(&hook);
    auto* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
    auto* ctx = PxCreateCudaContextManager(*foundation, PxCudaContextManagerDesc());
    ok = ok && physics && ctx && ctx->contextIsValid() && capture(*ctx, file);
    if(ctx) ctx->release();
    if(physics) physics->release();
#else
    regressionDevice::config.enableValidation = true;
    auto* ctx = PxCreateVulkanContext(*foundation, regressionDevice::config);
    if(ctx)
    {
        regressionDevice::report(*ctx);
        RendererDevice renderer;
        auto* shared = renderer.create(*foundation, *ctx);
        ok = ok && shared && replay(*shared, file);
        if(shared) shared->release();
        ok = ok && renderer.verifyAfterRelease();
    }
    else ok = false;
    if(ctx) ctx->release();
#endif
    if(file && std::fclose(file)) ok = false;
    foundation->release();
    if(ok) std::puts("Array converter: 6 packed streams, guards and bit patterns passed");
    return ok ? 0 : 2;
}
