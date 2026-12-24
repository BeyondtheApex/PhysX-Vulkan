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
struct Payload { float data[64]; };
struct Direct
{
    PxScene& scene;
    Context& ctx;
#ifdef TEST_CUDA
    using C=Ext::PxCudaHelpersExt;
    PxU32* ids=nullptr;
    float* buf=nullptr;
    ~Direct()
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
    ~Direct()
    {
        if(signal) vkDestroySemaphore(device,signal,nullptr);
        if(fence) vkDestroyFence(device,fence,nullptr);
    }
    bool asynchronous(PxVulkanArticulationCompute r)
    {
        Payload expected;
        std::memcpy(&expected,buf.mapped,sizeof(expected));
        std::memset(buf.mapped,0,sizeof(expected));
        r.statusOffset=sizeof(Payload)-4;
        r.signal=signal;
        static_cast<PxU32*>(buf.mapped)[63]=PX_MAX_U32;
        if(!PxSubmitVulkanArticulationData(scene,ctx,r)) return false;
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
#endif
    Direct(PxScene& s,Context& c):scene(s),ctx(c) {}
    bool init(PxU32 id)
    {
#ifdef TEST_CUDA
        ids=C::allocDeviceBuffer<PxU32>(ctx,1);
        buf=C::allocDeviceBuffer<float>(ctx,64);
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
        if(!ids.init(d,4,true) || !buf.init(d,sizeof(Payload),true)) return false;
        std::memcpy(ids.mapped,&id,4);
        return true;
#endif
    }
#ifndef TEST_CUDA
    void refresh(PxU32 id) { std::memcpy(ids.mapped,&id,4); }
#endif
    template<class T> bool invoke(Payload& p,T type)
    {
#ifdef TEST_CUDA
        C::copyHToD(ctx,buf,p.data,64);
        if(!sync()) return false;
        auto& api=scene.getDirectGPUAPI();
        if constexpr(std::is_same_v<T,Write::Enum>)
            { if(!api.setArticulationData(buf,ids,type,1)) return false; }
        else if constexpr(std::is_same_v<T,Read::Enum>)
        {
            if(!api.getArticulationData(buf,ids,type,1)) return false;
        }
        else if(!api.computeArticulationData(buf,ids,type,1)) return false;
        C::copyDToH(ctx,p.data,buf,64);
        return sync();
#else
        std::memcpy(buf.mapped,&p,sizeof(p));
        using Request=std::conditional_t<std::is_same_v<T,Write::Enum>,PxVulkanArticulationWrite,
            std::conditional_t<std::is_same_v<T,Read::Enum>,PxVulkanArticulationRead,PxVulkanArticulationCompute>>;
        Request r;
        r.indices=ids.buffer;
        r.indexBytes=4;
        r.data=buf.buffer;
        r.dataBytes=sizeof(Payload);
        r.type=type;
        r.count=1;
        if constexpr(std::is_same_v<T,Write::Enum>)
            { if(!PxSetVulkanArticulationData(scene,ctx,r)) return false; }
        else if constexpr(std::is_same_v<T,Read::Enum>)
        {
            if(!PxGetVulkanArticulationData(scene,ctx,r)) return false;
        }
        else if(!PxComputeVulkanArticulationData(scene,ctx,r) ||
                (type!=Op::eUPDATE_KINEMATIC && type!=Op::eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION &&
                 !asynchronous(r))) return false;
        std::memcpy(&p,buf.mapped,sizeof(p));
        return true;
#endif
    }
};
struct World
{
    PxScene* scene=nullptr;
    PxArticulationReducedCoordinate* tree=nullptr;
    ~World() { PX_RELEASE(tree); PX_RELEASE(scene); }
};
}
