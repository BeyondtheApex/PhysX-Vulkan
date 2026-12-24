// SPDX-License-Identifier: Apache-2.0
// Build this executable separately so production objects have no fault hooks.
#include "ComputePass.h"
#include "RegressionDevice.h"
#include "extensions/PxDefaultAllocator.h"
#include "foundation/PxPhysicsVersion.h"
#include "foundation/PxErrorCallback.h"
#include <tuple>
#include <thread>
#include <atomic>
#include <mutex>
#include <cstdio>
#include <cstring>

namespace fault
{
int countdown=0;
bool pending=false;
unsigned injected=0;
bool hit()
{
    if(!countdown || --countdown) return false;
    pending=true;
    ++injected;
    return true;
}
template<typename... Args> VkResult poison(Args... args)
{
    // A failing driver need not preserve a null output. Make stale use visible.
    auto* value=std::get<sizeof...(Args)-1>(std::tie(args...));
    std::memset(value,0x55,sizeof(*value));
    return VK_ERROR_OUT_OF_HOST_MEMORY;
}
}
#define FAIL_OUTPUT(fn,...) (fault::hit() ? fault::poison(__VA_ARGS__) : fn(__VA_ARGS__))
#define vkCreateInstance(...) FAIL_OUTPUT(vkCreateInstance,__VA_ARGS__)
#define vkCreatePipelineCache(...) FAIL_OUTPUT(vkCreatePipelineCache,__VA_ARGS__)
#define vkCreateDevice(...) FAIL_OUTPUT(vkCreateDevice,__VA_ARGS__)
#define vkCreateBuffer(...) FAIL_OUTPUT(vkCreateBuffer,__VA_ARGS__)
#define vkAllocateMemory(...) FAIL_OUTPUT(vkAllocateMemory,__VA_ARGS__)
#define vkBindBufferMemory(...) (fault::hit() ? VK_ERROR_OUT_OF_HOST_MEMORY : vkBindBufferMemory(__VA_ARGS__))
#define vkMapMemory(...) FAIL_OUTPUT(vkMapMemory,__VA_ARGS__)
#define vkCreateCommandPool(...) FAIL_OUTPUT(vkCreateCommandPool,__VA_ARGS__)
#define vkAllocateCommandBuffers(...) FAIL_OUTPUT(vkAllocateCommandBuffers,__VA_ARGS__)
#define vkCreateFence(...) FAIL_OUTPUT(vkCreateFence,__VA_ARGS__)
#define vkCreateDescriptorSetLayout(...) FAIL_OUTPUT(vkCreateDescriptorSetLayout,__VA_ARGS__)
#define vkCreateDescriptorPool(...) FAIL_OUTPUT(vkCreateDescriptorPool,__VA_ARGS__)
#define vkAllocateDescriptorSets(...) FAIL_OUTPUT(vkAllocateDescriptorSets,__VA_ARGS__)
#define vkCreatePipelineLayout(...) FAIL_OUTPUT(vkCreatePipelineLayout,__VA_ARGS__)
#define vkCreateShaderModule(...) FAIL_OUTPUT(vkCreateShaderModule,__VA_ARGS__)
#define vkCreateComputePipelines(...) FAIL_OUTPUT(vkCreateComputePipelines,__VA_ARGS__)
#include "Context.cpp"
#include "ComputePass.cpp"
#include "VolumeStreams.cpp"

using namespace physx;
namespace {
struct Errors : PxErrorCallback
{
    bool failed=false;
    bool reject=false;
    void reportError(PxErrorCode::Enum code,const char* msg,const char*,int) override
    {
        if(reject && code==PxErrorCode::eINVALID_PARAMETER)
        {
            reject=false;
            return;
        }
        if(code==PxErrorCode::eOUT_OF_MEMORY && fault::pending)
        {
            fault::pending=false;
            return;
        }
        failed=true;
        std::fprintf(stderr,"Unexpected error %d %s\n",int(code),msg);
    }
};

#include "SharedDeviceRegression.h"

struct Storage
{
    vk::Context& ctx;
    vk::Buffer v,r,a;
    explicit Storage(vk::Context& c):ctx(c) {}
    ~Storage() { for(auto* b:{&v,&r,&a}) b->destroy(ctx.device); }

    bool dispatch(vk::ComputePass& pass,VkDescriptorSet set)
    {
        std::memset(v.mapped,0,size_t(v.size));
        auto* data=static_cast<float*>(v.mapped);
        data[0]=37.f;
        data[32*4]=-5.f;
        *static_cast<PxU32*>(a.mapped)=1;
        *static_cast<PxU32*>(r.mapped)=0;
        const vk::Buffer* streams[]={&v,&r,&a,&r};
        pass.updateBindings(streams,4,set);
        if(!pass.begin()) return false;
        pass.bind(pass.cmd,set);
        const PxU32 push[]={1,0,0,1,0,96,1,128,0};
        vkCmdPushConstants(pass.cmd,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(push),push);
        vkCmdDispatch(pass.cmd,1,1,1);
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        return pass.finish() && data[96*4]==37.f && data[97*4]==-5.f && !*static_cast<PxU32*>(a.mapped);
    }
};

bool exerciseVolume(vk::Context& ctx)
{
    using F=PxDeformableVolumeDataFlag;
    vk::VolumeStreams streams(ctx);
    vk::ComputePass pass(ctx);
    Storage stage(ctx);
    if(!pass.createCommands() || !stage.v.create(ctx,32*(5+84),true)) return false;
    for(int i=1;i<=3;++i)
    {
        const auto cmd=pass.cmd;
        fault::countdown=i;
        if(pass.createCommands() || fault::pending || fault::countdown || cmd!=pass.cmd ||
           !pass.begin() || !pass.finish() || !pass.createCommands()) return false;
    }
    for(int i=1;i<=6;++i)
    {
        fault::countdown=i;
        if(streams.attachCollision(5) || fault::pending || fault::countdown ||
           streams.get(F::ePOSITION_INVMASS) || streams.get(F::eREST_POSITION_INVMASS) ||
           !streams.attachCollision(5)) return false;
        const auto handle=streams.get(F::ePOSITION_INVMASS)->handle;
        fault::countdown=i;
        if(streams.attachSimulation(84) || fault::pending || fault::countdown ||
           streams.get(F::eSIM_POSITION_INVMASS) || streams.get(F::eSIM_VELOCITY) ||
           !streams.attachSimulation(84) || streams.get(F::ePOSITION_INVMASS)->handle!=handle) return false;
        std::memset(stage.v.mapped,i,size_t(stage.v.size));
        if(!pass.begin() || !streams.upload(pass.cmd,stage.v,F::eALL) || !pass.finish()) return false;
        std::memset(stage.v.mapped,0,size_t(stage.v.size));
        if(!pass.begin() || !streams.download(pass.cmd,stage.v,F::eALL) || !pass.finish()) return false;
        for(size_t j=0;j<stage.v.size;++j) if(static_cast<PxU8*>(stage.v.mapped)[j]!=i) return false;
        streams.detachCollision();
        streams.detachSimulation();
    }
    return true;
}

bool exercise(vk::Context& ctx)
{
    Storage s(ctx);
    for(int i=1;i<=4;++i)
    {
        fault::countdown=i;
        if(s.v.create(ctx,2048,true,true,true) || fault::pending || fault::countdown ||
           s.v.handle || s.v.memory || s.v.mapped || s.v.size || s.v.indirect) return false;
        if(!s.v.create(ctx,2048,true,true,true) || !s.v.mapped || !s.v.indirect) return false;
        s.v.destroy(ctx.device);
    }
    if(!s.v.create(ctx,2048,true) || !s.a.create(ctx,4,true) || !s.r.create(ctx,4,true)) return false;
    vk::ComputePass pass(ctx);
    VkDescriptorSet extra[2]={};
    static const PxU32 code[]={
#include "TgsAverage.inl"
    };
    // Five pool/layout/fence/command operations, three set allocations,
    // one pipeline layout, one module and one pipeline.
    for(int i=1;i<=11;++i)
    {
        // A distinct (still compatible with the shader) push range forces
        // a cold build at every injection site, including the final three.
        const PxU32 size=36+4*(i-1);
        auto create=[&]() { return pass.create(code,sizeof(code),size,4,extra,2); };
        const auto old=pass.pipeline;
        const auto a=extra[0],b=extra[1];
        fault::countdown=i;
        if(create() || fault::pending || fault::countdown || pass.pipeline!=old || extra[0]!=a || extra[1]!=b)
            return false;
        if(old && (!s.dispatch(pass,a) || !s.dispatch(pass,b))) return false;
        if(!create() || pass.pipeline==old || !s.dispatch(pass,pass.set)) return false;
    }

    // Two simultaneous cold requests must publish one immutable program.
    // Descriptor pools, fences and command recording remain private.
    vk::ComputePass first(ctx),second(ctx);
    bool ok=false;
    std::thread worker([&]() { ok=first.create(code,sizeof(code),80,4); });
    const bool other=second.create(code,sizeof(code),80,4);
    worker.join();
    if(!ok || !other || first.pipeline!=second.pipeline || first.pipelineLayout!=second.pipelineLayout ||
       first.set==second.set || first.descriptors==second.descriptors || first.cmd==second.cmd ||
       first.fence==second.fence || !s.dispatch(first,first.set) || !s.dispatch(second,second.set)) return false;
    const auto original=first.pipeline;
    if(!first.createCommands() || !second.createCommands()) return false;

    // Check reuse after both original owners are gone. A change to the
    // SPIR-V id bound keeps this module valid but changes its bytes.
    PxU32 copy[sizeof(code)/4];
    std::memcpy(copy,code,sizeof(code));
    if(!first.create(copy,sizeof(copy),80,4) || first.pipeline!=original || !s.dispatch(first,first.set)) return false;
    ++copy[3];
    if(!second.create(copy,sizeof(copy),80,4) || second.pipeline==original || !s.dispatch(second,second.set)) return false;
    --copy[3];
    if(!second.create(copy,sizeof(copy),80,4) || second.pipeline!=original || !s.dispatch(second,second.set)) return false;
    std::puts("Vulkan pipeline reuse: concurrent publication, private descriptors, byte identity and 5 dispatches");
    return true;
}
}

int main(int argc,char** argv)
{
    if(!regressionDevice::parse(argc,argv,1)) return 5;
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
    auto& config=regressionDevice::config;
    config.enableValidation=true;
    for(int i=1;i<=3;++i)
    {
        fault::countdown=i;
        if(PxCreateVulkanContext(*foundation,config) || fault::pending || fault::countdown) return 2;
    }
    auto* ctx=PxCreateVulkanContext(*foundation,config);
    if(!ctx) return 3;
    regressionDevice::report(*ctx);
    const bool ok=sharedDevice::checkDevice(*foundation,static_cast<vk::Context&>(*ctx),errors) &&
        exercise(static_cast<vk::Context&>(*ctx)) && exerciseVolume(static_cast<vk::Context&>(*ctx));
    ctx->release();
    foundation->release();
    if(!ok || errors.failed || fault::injected!=34) return 4;
    std::puts("Vulkan resource recovery: 34 injected failures, 31 verified GPU dispatches, 6 volume round trips");
    return 0;
}
