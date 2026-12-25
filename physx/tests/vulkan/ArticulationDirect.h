// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneTrace.h"
#include <type_traits>
#ifndef TEST_CUDA
#include "RegressionAllocation.h"
#endif

namespace {
using Op=PxArticulationGPUAPIComputeType;
using Write=PxArticulationGPUAPIWriteType;
using Read=PxArticulationGPUAPIReadType;
template<PxU32 Width> struct DirectAPI
{
    struct Block { float data[Width]; };
    PxScene& scene;
    Context& ctx;
#ifdef TEST_CUDA
    using C=Ext::PxCudaHelpersExt;
    PxU32* ids=nullptr;
    float* buf=nullptr;
    ~DirectAPI()
    {
        if(ids) C::freeDeviceBuffer(ctx,ids);
        if(buf) C::freeDeviceBuffer(ctx,buf);
    }
    bool sync()
    {
        PxScopedCudaLock lock(ctx);
        return !ctx.getCudaContext()->streamSynchronize(nullptr);
    }
#else
    RegressionAllocation ids,buf;
    VkDevice device=VK_NULL_HANDLE;
    VkSemaphore signal=VK_NULL_HANDLE;
    VkFence fence=VK_NULL_HANDLE;
    ~DirectAPI()
    {
        if(signal) vkDestroySemaphore(device,signal,nullptr);
        if(fence) vkDestroyFence(device,fence,nullptr);
    }
    bool consume(const Block& expected)
    {
        VkSubmitInfo info={};
        info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        const VkPipelineStageFlags stage=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        info.pWaitSemaphores=&signal;
        info.pWaitDstStageMask=&stage;
        info.waitSemaphoreCount=1;
        if(PxSubmitVulkan(ctx,info,fence)!=VK_SUCCESS ||
           vkWaitForFences(device,1,&fence,VK_TRUE,10000000000ull)!=VK_SUCCESS)
        {
            vkDeviceWaitIdle(device);
            return false;
        }
        return vkResetFences(device,1,&fence)==VK_SUCCESS && !std::memcmp(&expected,buf.mapped,sizeof(expected));
    }
    bool asynchronous(PxVulkanArticulationCompute r,const Block& original)
    {
        Block expected;
        std::memcpy(&expected,buf.mapped,sizeof(expected));
        // Centroidal momentum consumes the mass and bias from this same buffer.
        std::memcpy(buf.mapped,&original,sizeof(original));
        r.statusOffset=sizeof(Block)-4;
        r.signal=signal;
        static_cast<PxU32*>(buf.mapped)[Width-1]=PX_MAX_U32;
        return PxSubmitVulkanArticulationData(scene,ctx,r) && consume(expected);
    }
#endif
    DirectAPI(PxScene& s,Context& c):scene(s),ctx(c) {}
    bool init(PxU32 id)
    {
#ifdef TEST_CUDA
        ids=C::allocDeviceBuffer<PxU32>(ctx,1);
        buf=C::allocDeviceBuffer<float>(ctx,Width);
        if(!ids || !buf) return false;
        C::copyHToD(ctx,ids,&id,1);
        return sync();
#else
        const auto d=PxGetVulkanDevice(ctx);
        device=d.device;
        VkSemaphoreCreateInfo si={};
        si.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkFenceCreateInfo fi={};
        fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if(vkCreateSemaphore(device,&si,nullptr,&signal)!=VK_SUCCESS ||
           vkCreateFence(device,&fi,nullptr,&fence)!=VK_SUCCESS) return false;
        if(!ids.init(d,4,true) || !buf.init(d,sizeof(Block),true)) return false;
        std::memcpy(ids.mapped,&id,4);
        return true;
#endif
    }
#ifndef TEST_CUDA
    void refresh(PxU32 id) { std::memcpy(ids.mapped,&id,4); }
#endif
    template<class T> bool invoke(Block& p,T type)
    {
#ifdef TEST_CUDA
        C::copyHToD(ctx,buf,p.data,Width);
        if(!sync()) return false;
        auto& api=scene.getDirectGPUAPI();
        if constexpr(std::is_same_v<T,Write::Enum>)
            { if(!api.setArticulationData(buf,ids,type,1)) return false; }
        else if constexpr(std::is_same_v<T,Read::Enum>)
        {
            if(!api.getArticulationData(buf,ids,type,1)) return false;
        }
        else if(!api.computeArticulationData(buf,ids,type,1)) return false;
        C::copyDToH(ctx,p.data,buf,Width);
        return sync();
#else
        std::memcpy(buf.mapped,&p,sizeof(p));
        using Request=std::conditional_t<std::is_same_v<T,Write::Enum>,PxVulkanArticulationWrite,
            std::conditional_t<std::is_same_v<T,Read::Enum>,PxVulkanArticulationRead,PxVulkanArticulationCompute>>;
        Request r;
        r.indices=ids.buffer;
        r.indexBytes=4;
        r.data=buf.buffer;
        r.dataBytes=sizeof(Block);
        r.type=type;
        r.count=1;
        if constexpr(std::is_same_v<T,Write::Enum>)
        {
#ifdef TEST_ARTICULATION_SUBMIT_WRITE
            r.statusOffset=sizeof(Block)-4;
            r.signal=signal;
            static_cast<PxU32*>(buf.mapped)[Width-1]=PX_MAX_U32;
            Block expected=p;
            expected.data[Width-1]=0;
            if(!PxSubmitVulkanArticulationWrite(scene,ctx,r) || !consume(expected)) return false;
#else
            if(!PxSetVulkanArticulationData(scene,ctx,r)) return false;
#endif
        }
        else if constexpr(std::is_same_v<T,Read::Enum>)
        {
            if(!PxGetVulkanArticulationData(scene,ctx,r)) return false;
        }
#ifdef TEST_ARTICULATION_SUBMIT_UPDATE
        else if(type==Op::eUPDATE_KINEMATIC)
        {
            r.statusOffset=sizeof(Block)-4;
            r.signal=signal;
            static_cast<PxU32*>(buf.mapped)[Width-1]=PX_MAX_U32;
            Block expected=p;
            expected.data[Width-1]=0;
            if(!PxSubmitVulkanArticulationData(scene,ctx,r) || !consume(expected)) return false;
        }
#endif
        else if(!PxComputeVulkanArticulationData(scene,ctx,r) ||
                (type!=Op::eUPDATE_KINEMATIC &&
                 (type!=Op::eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION ||
                  scene.getFlags().isSet(PxSceneFlag::eENABLE_DIRECT_GPU_API)) &&
                 !asynchronous(r,p))) return false;
        std::memcpy(&p,buf.mapped,sizeof(p));
        return true;
#endif
    }
};
using Direct=DirectAPI<64>;
using Payload=Direct::Block;
struct World
{
    PxScene* scene=nullptr;
    PxArticulationReducedCoordinate* tree=nullptr;
    ~World() { PX_RELEASE(tree); PX_RELEASE(scene); }
};
}
