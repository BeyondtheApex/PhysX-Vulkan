// SPDX-License-Identifier: Apache-2.0
// Separate executable. Fault injection is local to this translation unit.
#include "ComputePass.h"
#include "RegressionDevice.h"
#include "extensions/PxDefaultAllocator.h"
#include "foundation/PxPhysicsVersion.h"
#include "foundation/PxErrorCallback.h"
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace watch {
VkBuffer lastDestroyed=VK_NULL_HANDLE;
bool failWait=false;
unsigned polls=0;
void destroy(VkDevice device,VkBuffer b,const VkAllocationCallbacks* callbacks) {
    vkDestroyBuffer(device,b,callbacks);
    lastDestroyed=b;
}
VkResult wait(VkDevice device,uint32_t count,const VkFence* fences,VkBool32 all,uint64_t timeout) {
    if(failWait) {
        failWait=false;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    return vkWaitForFences(device,count,fences,all,timeout);
}
VkResult poll(VkDevice device,VkFence fence) {
    if(!polls++) return VK_NOT_READY;
    return vkGetFenceStatus(device,fence);
}
}
#define vkDestroyBuffer(...) watch::destroy(__VA_ARGS__)
#define vkWaitForFences(...) watch::wait(__VA_ARGS__)
#define vkGetFenceStatus(...) watch::poll(__VA_ARGS__)
#include "Context.cpp"
#include "ComputePass.cpp"
#undef vkGetFenceStatus
#undef vkWaitForFences
#undef vkDestroyBuffer

namespace {
using namespace physx;
#define EXPECT(x) do { if(!(x)) { std::fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);return false; } } while(false)
static_assert(sizeof(void*)!=8 || (sizeof(PxVulkanExternalDeviceDesc)==56 &&
    offsetof(PxVulkanExternalDeviceDesc,enabledFeatures)==52),"preview external descriptor ABI");

struct ErrorSink final : PxErrorCallback {
    PxErrorCode::Enum expected=PxErrorCode::eNO_ERROR;
    bool unexpected=false;
    void reportError(PxErrorCode::Enum code,const char* msg,const char*,int) override {
        if(expected==code && expected!=PxErrorCode::eNO_ERROR) expected=PxErrorCode::eNO_ERROR;
        else { unexpected=true;std::fprintf(stderr,"Unexpected PhysX error %d: %s\n",int(code),msg); }
    }
    bool clean() const {return !unexpected && expected==PxErrorCode::eNO_ERROR;}
};

struct Owner final : PxVulkanDeviceOwner {
    int refs=1;
    std::mutex mutex;
    void acquireReference() override {++refs;}
    void release() override {--refs;}
    void lockQueue() override {mutex.lock();}
    void unlockQueue() override {mutex.unlock();}
};
struct Client {
    PxVulkanContext* c;
    ~Client() {if(c)c->release();}
};
struct Bank {
    enum Mode { Normal, FailedToken, BadHost, BadDevice, MissingToken } mode=Normal;
    static constexpr VkDeviceSize blockBytes=1u<<20;
    struct Block {
        VkDeviceMemory memory=VK_NULL_HANDLE;
        unsigned char* base=nullptr;
        VkDeviceSize cursor=16;
    } blocks[2][VK_MAX_MEMORY_TYPES];
    struct Token {
        VkBuffer buffer=VK_NULL_HANDLE;
        Block* block=nullptr;
        VkDeviceSize offset=0;
        bool returned=false;
    } tokens[12];
    VkDevice device;
    std::mutex mutex;
    unsigned issued=0,returned=0;
    bool bad=false;
    explicit Bank(VkDevice d) : device(d) {}
    ~Bank() {
        for(auto& group:blocks) for(auto& block:group) {
            if(block.base) vkUnmapMemory(device,block.memory);
            if(block.memory) vkFreeMemory(device,block.memory,nullptr);
        }
    }
    static VkResult bind(void* user,VkBuffer buffer,const VkMemoryRequirements& r,
                         bool host,void*& token,void*& mapping) {
        auto& b=*static_cast<Bank*>(user);
        std::lock_guard<std::mutex> guard(b.mutex);
        if(!r.size || !r.alignment || !r.memoryTypeBits || (r.memoryTypeBits&(r.memoryTypeBits-1)) ||
           (host && r.alignment<16) || b.issued>=12 || mapping || token) {
            b.bad=true;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        watch::lastDestroyed=VK_NULL_HANDLE;
        if(b.mode==MissingToken) return VK_SUCCESS; // Invalid successful output.
        unsigned index=0;
        while(!(r.memoryTypeBits&(1u<<index))) ++index;
        auto& page=b.blocks[host?1:0][index];
        const VkDeviceSize at=(page.cursor+r.alignment-1)&~(r.alignment-1);
        auto& item=b.tokens[b.issued++];
        item={buffer,&page,at,false};
        token=&item;
        if(b.mode==FailedToken) return VK_ERROR_OUT_OF_HOST_MEMORY;
        if(at>=blockBytes || r.size>blockBytes-at) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        if(!page.memory) {
            VkMemoryAllocateInfo alloc{};
            alloc.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            alloc.allocationSize=blockBytes;
            alloc.memoryTypeIndex=index;
            VkDeviceMemory memory;
            const VkResult code=vkAllocateMemory(b.device,&alloc,nullptr,&memory);
            if(code!=VK_SUCCESS) return code;
            page.memory=memory;
            if(host) {
                void* base=nullptr;
                const VkResult status=vkMapMemory(b.device,memory,0,VK_WHOLE_SIZE,0,&base);
                if(status!=VK_SUCCESS) return status;
                page.base=static_cast<unsigned char*>(base);
            }
        }
        const VkResult bound=vkBindBufferMemory(b.device,buffer,page.memory,at);
        if(bound!=VK_SUCCESS) return bound;
        page.cursor=at+r.size;
        if(host) mapping=page.base+at+(b.mode==BadHost?1:0);
        if(b.mode==BadDevice) mapping=&item; // Non-null is forbidden for device-only buffers.
        return VK_SUCCESS;
    }
    static void release(void* user,void* token) {
        auto& b=*static_cast<Bank*>(user);
        std::lock_guard<std::mutex> guard(b.mutex);
        auto& item=*static_cast<Token*>(token);
        if(item.returned || watch::lastDestroyed!=item.buffer) b.bad=true;
        item.returned=true;
        ++b.returned;
    }
};

struct Owned {
    VkDevice device;
    vk::Buffer a,b,local;
    explicit Owned(VkDevice d) : device(d) {}
    ~Owned() {a.destroy(device);b.destroy(device);local.destroy(device);}
};
bool test(PxFoundation& foundation,vk::Context& native,ErrorSink& errors) {
    Owner owner;
    PxVulkanExternalDeviceDesc desc;
    desc.owner=&owner;
    desc.handles=PxGetVulkanDevice(native);
    desc.queue=native.queue;
    desc.instanceApiVersion=native.capabilities.apiVersion;
    desc.enabledFeatures=native.capabilities.enabledFeatures;
    {
        Client legacy{PxCreateVulkanContextFromDevice(foundation,desc)};
        EXPECT(legacy.c && owner.refs==2);
    }
    EXPECT(owner.refs==1);
    Bank bank(native.device);
    PxVulkanBufferAllocator pool{};
    pool.user=&bank;
    pool.bind=&Bank::bind;
    pool.release=&Bank::release;
    for(unsigned i=0;i<2;i++) {
        auto invalid=pool;
        if(i) invalid.bind=nullptr;
        else invalid.release=nullptr;
        errors.expected=PxErrorCode::eINVALID_PARAMETER;
        Client rejected{PxCreateVulkanContextFromDeviceWithAllocator(foundation,desc,invalid)};
        EXPECT(!rejected.c && owner.refs==1 && errors.clean());
    }
    {
        Client client{PxCreateVulkanContextFromDeviceWithAllocator(foundation,desc,pool)};
        EXPECT(client.c && owner.refs==2);
        pool={}; // Context must hold a copy, not a reference to this argument.
        auto& ctx=static_cast<vk::Context&>(*client.c);
        PxSetVulkanComputeStatisticsEnabled(ctx,true);
        EXPECT(PxBeginVulkanSceneReuse(ctx,1u<<20,1));
        {
            Owned s(ctx.device);
            const Bank::Mode cases[]={Bank::FailedToken,Bank::BadHost,Bank::BadDevice,Bank::MissingToken};
            for(auto mode:cases) {
                bank.mode=mode;
                errors.expected=mode==Bank::FailedToken?PxErrorCode::eOUT_OF_MEMORY:PxErrorCode::eINVALID_OPERATION;
                EXPECT(!s.a.create(ctx,4096,mode!=Bank::BadDevice));
                EXPECT(errors.clean() && !bank.bad && bank.issued==bank.returned);
                EXPECT(!s.a.handle && !s.a.ownsStorage() && !s.a.mapped && !s.a.size);
            }
            bank.mode=Bank::Normal;
            EXPECT(s.a.create(ctx,4096,true) && s.b.create(ctx,4096,true) && s.local.create(ctx,4096,false));
            EXPECT(!s.local.mapped && s.local.token && s.a.mapped && s.b.mapped && s.a.token && s.b.token);
            const auto& t=*static_cast<Bank::Token*>(s.a.token);
            const auto& u=*static_cast<Bank::Token*>(s.b.token);
            EXPECT(t.block==u.block && t.offset && u.offset>=t.offset+s.a.allocation);
            const auto live=PxGetVulkanComputeStatistics(ctx);
            EXPECT(live.mappedBytes==s.a.allocation+s.b.allocation && live.deviceBytes>=s.local.allocation);
            vk::ComputePass pass(ctx);
            EXPECT(pass.createCommands());
            std::memset(s.a.mapped,0x4e,4096);
            std::memset(s.b.mapped,0xcd,4096);
            EXPECT(pass.begin());
            VkBufferCopy copy{0,0,4096};
            vkCmdCopyBuffer(pass.cmd,s.a.handle,s.local.handle,1,&copy);
            VkMemoryBarrier barrier{};
            barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,1,&barrier,0,nullptr,0,nullptr);
            vkCmdCopyBuffer(pass.cmd,s.local.handle,s.b.handle,1,&copy);
            errors.expected=PxErrorCode::eOUT_OF_MEMORY;
            watch::failWait=true;
            EXPECT(!pass.finish() && !watch::failWait && watch::polls>=2 && errors.clean());
            EXPECT(!std::memcmp(s.a.mapped,s.b.mapped,4096));
            EXPECT(vkGetFenceStatus(ctx.device,pass.fence)==VK_SUCCESS);
            for(unsigned i=0;i<130;i++) EXPECT(pass.begin() && pass.finish());
            const auto stats=PxGetVulkanComputeStatistics(ctx);
            EXPECT(stats.submissions==130);
            PxVulkanComputeInterval pairs[128]={};
            if(ctx.capabilities.timestampValidBits) {
                EXPECT(stats.timedSubmissions==130);
                EXPECT(PxCopyVulkanComputeIntervals(ctx,2,128,pairs));
                auto first=pairs[0];
                EXPECT(!PxCopyVulkanComputeIntervals(ctx,1,1,pairs));
                EXPECT(!PxCopyVulkanComputeIntervals(ctx,129,2,pairs));
                EXPECT(!PxCopyVulkanComputeIntervals(ctx,2,1,nullptr));
                EXPECT(!std::memcmp(&first,pairs,sizeof(first)));
            }
            PxResetVulkanComputeStatistics(ctx);
            const auto reset=PxGetVulkanComputeStatistics(ctx);
            EXPECT(!reset.timedSubmissions && !reset.submissions && reset.deviceBytes==live.deviceBytes &&
                   reset.mappedBytes==live.mappedBytes && reset.peakMappedBytes==live.mappedBytes &&
                   reset.peakDeviceBytes==live.deviceBytes && !PxCopyVulkanComputeIntervals(ctx,0,1,pairs));
        }
        const auto end=PxGetVulkanComputeStatistics(ctx);
        const auto reuse=PxEndVulkanSceneReuse(ctx);
        EXPECT(!end.deviceBytes && !end.mappedBytes && !reuse.retained && !reuse.reused && reuse.retainedPools==1);
        EXPECT(!bank.bad && bank.issued==6 && bank.issued==bank.returned);
    }
    EXPECT(owner.refs==1 && errors.clean());
    std::printf("PASS external allocator, tokens=%u released=%u, wait recovery, ring=128, timestampBits=%u\n",
                bank.issued,bank.returned,native.capabilities.timestampValidBits);
    return true;
}
}

int main(int argc,char** argv) {
    if(!regressionDevice::parse(argc,argv,1)) return 2;
    physx::PxDefaultAllocator allocator;
    ErrorSink errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 3;
    regressionDevice::config.enableValidation=true;
    bool ok=false;
    {
        Client native{physx::PxCreateVulkanContext(*foundation,regressionDevice::config)};
        if(native.c) {
            regressionDevice::report(*native.c);
            ok=test(*foundation,static_cast<physx::vk::Context&>(*native.c),errors);
        }
    }
    foundation->release();
    return ok && errors.clean()?0:4;
}
