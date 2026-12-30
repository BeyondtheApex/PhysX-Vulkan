// SPDX-License-Identifier: Apache-2.0
#include "Context.h"

namespace physx { namespace vk {

// The lifetime of this window is changed only under exclusive context
// access. Multiple scene workers may still create or destroy buffers inside
// the window. Keep their critical sections short and out of the driver.
class SceneReuse : public PxUserAllocated
{
    struct Entry
    {
        VkDeviceMemory memory;
        VkDeviceSize bytes;
        PxU32 type;
    };
    struct Commands
    {
        VkCommandPool pool;
        VkCommandBuffer buffer;
        VkFence fence;
        VkPipeline program;
    };
    static constexpr PxU32 capacity=192;
    Entry entries[capacity];
    Commands commands[capacity];
    PxU32 size=0;
    PxU32 pools=0;
    PxU64 bytes=0;
    const PxU64 limit;
    const PxU32 maxPools;
    PxMutex lock;

public:
    PxVulkanSceneReuseStatistics stats={};
    SceneReuse(PxU64 byteLimit,PxU32 commandLimit) : limit(byteLimit),maxPools(commandLimit) {}

    bool retain(VkDevice device,VkCommandPool pool,VkCommandBuffer buffer,VkFence fence,VkPipeline program)
    {
        if(!maxPools || !pool || !buffer || !fence) return false;
        // Discard all recording and old descriptor references before
        // parking a pool. A reset failure takes the usual destruction path.
        if(vkResetCommandPool(device,pool,0)!=VK_SUCCESS ||
           vkResetFences(device,1,&fence)!=VK_SUCCESS)
        {
            PxMutex::ScopedLock guard(lock);
            ++stats.discardedPools;
            return false;
        }
        PxMutex::ScopedLock guard(lock);
        if(pools>=maxPools)
        {
            ++stats.discardedPools;
            return false;
        }
        commands[pools++]={pool,buffer,fence,program};
        stats.peakPools=PxMax(stats.peakPools,pools);
        ++stats.retainedPools;
        return true;
    }

    bool take(VkCommandPool& pool,VkCommandBuffer& buffer,VkFence& fence,VkPipeline program)
    {
        if(!maxPools) return false;
        // A pool from a pass using this program is likely to have the
        // right internal storage. Never transfer the recorded workload.
        PxMutex::ScopedLock guard(lock);
        for(PxU32 i=pools;i;--i)
        {
            const auto& item=commands[i-1];
            if(item.program!=program) continue;
            pool=item.pool;
            buffer=item.buffer;
            fence=item.fence;
            commands[i-1]=commands[--pools];
            ++stats.reusedPools;
            return true;
        }
        ++stats.missedPools;
        return false;
    }

    bool put(VkDeviceMemory memory,VkDeviceSize count,PxU32 type)
    {
        PxMutex::ScopedLock guard(lock);
        if(size==capacity || count>limit-bytes)
        {
            ++stats.discarded;
            return false;
        }
        entries[size++]={memory,count,type};
        bytes+=count;
        stats.peakBytes=PxMax(stats.peakBytes,bytes);
        ++stats.retained;
        return true;
    }

    VkDeviceMemory take(VkDeviceSize count,PxU32 type)
    {
        PxMutex::ScopedLock guard(lock);
        for(PxU32 i=size;i;--i)
        {
            const Entry& item=entries[i-1];
            if(item.bytes!=count || item.type!=type) continue;
            const VkDeviceMemory memory=item.memory;
            entries[i-1]=entries[--size];
            bytes-=count;
            ++stats.reused;
            stats.reusedBytes+=count;
            return memory;
        }
        ++stats.missed;
        return VK_NULL_HANDLE;
    }

    bool drain(VkDevice device)
    {
        Commands expired[capacity];
        VkDeviceMemory released[capacity];
        PxU32 count=0,commandCount=0;
        {
            PxMutex::ScopedLock guard(lock);
            commandCount=pools;
            for(PxU32 i=0;i<pools;++i) expired[i]=commands[i];
            pools=0;
            count=size;
            for(PxU32 i=0;i<count;++i) released[i]=entries[i].memory;
            bytes=0;
            size=0;
        }
        for(PxU32 i=0;i<commandCount;++i)
        {
            vkDestroyCommandPool(device,expired[i].pool,nullptr);
            vkDestroyFence(device,expired[i].fence,nullptr);
        }
        for(PxU32 i=0;i<count;++i) vkFreeMemory(device,released[i],nullptr);
        return count!=0 || commandCount!=0;
    }
};

bool Context::retainCommands(VkCommandPool pool,VkCommandBuffer buffer,VkFence fence,VkPipeline program)
{
    return reuse->retain(device,pool,buffer,fence,program);
}

bool Context::takeCommands(VkCommandPool& pool,VkCommandBuffer& buffer,VkFence& fence,VkPipeline program)
{
    return reuse->take(pool,buffer,fence,program);
}

using Feature = PxVulkanDeviceFeature;

void Context::queryCapabilities(PxU32 version)
{
    capabilities.apiVersion=PxMin(version,properties.apiVersion);
    capabilities.timestampPeriod=properties.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(physical,&memory);
    VkPhysicalDeviceFeatures2 features={};
    features.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline={};
    timeline.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    features.pNext=&timeline;
#if defined(VK_VERSION_1_3)
    VkPhysicalDeviceSynchronization2Features sync={};
    sync.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    if(capabilities.apiVersion>=VK_API_VERSION_1_3) timeline.pNext=&sync;
#endif
#if defined(VK_VERSION_1_4)
    VkPhysicalDeviceVulkan14Features core14={};
    core14.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES;
    if(capabilities.apiVersion>=VK_API_VERSION_1_4) sync.pNext=&core14;
#endif
    vkGetPhysicalDeviceFeatures2(physical,&features);
    PxU32& supported=capabilities.supportedFeatures;
    if(timeline.timelineSemaphore) supported|=Feature::eTIMELINE_SEMAPHORE;
#if defined(VK_VERSION_1_3)
    if(sync.synchronization2) supported|=Feature::eSYNCHRONIZATION_2;
#endif
#if defined(VK_VERSION_1_4)
    if(core14.maintenance5) supported|=Feature::eMAINTENANCE_5;
    if(core14.pushDescriptor) supported|=Feature::ePUSH_DESCRIPTOR;
#endif
}

bool Context::loadFunctions(VkDevice logical)
{
#if defined(VK_VERSION_1_3)
    if(capabilities.enabledFeatures & Feature::eSYNCHRONIZATION_2)
    {
        submit2=reinterpret_cast<PFN_vkQueueSubmit2>(vkGetDeviceProcAddr(logical,"vkQueueSubmit2"));
        if(!submit2) return false;
    }
#else
    PX_UNUSED(logical);
#endif
    return true;
}

bool Context::init(const PxVulkanExternalDeviceDesc& desc,const PxVulkanBufferAllocator& allocator)
{
    const PxVulkanDevice& h=desc.handles;
    if(bool(allocator.bind)!=bool(allocator.release)) return false;
    if(!desc.owner || !desc.queue || !h.instance || !h.device || !h.physicalDevice ||
       desc.instanceApiVersion<VK_API_VERSION_1_2 || (desc.instanceApiVersion>>29)!=0) return false;
    vkGetPhysicalDeviceProperties(h.physicalDevice,&properties);
    if(properties.apiVersion<VK_API_VERSION_1_2 || properties.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU) return false;
    PxU32 count=0;
    vkGetPhysicalDeviceQueueFamilyProperties(h.physicalDevice,&count,nullptr);
    PxArray<VkQueueFamilyProperties> families;
    if(h.queueFamily>=count || !families.resize(count)) return false;
    vkGetPhysicalDeviceQueueFamilyProperties(h.physicalDevice,&count,families.begin());
    if(h.queueFamily>=count || !(families[h.queueFamily].queueFlags & VK_QUEUE_COMPUTE_BIT)) return false;
    family=h.queueFamily;
    capabilities.timestampValidBits=families[family].timestampValidBits;
    physical=h.physicalDevice;
    queryCapabilities(desc.instanceApiVersion);
    if(desc.enabledFeatures & ~capabilities.supportedFeatures) return false;
    capabilities.enabledFeatures=desc.enabledFeatures;
    if(!loadFunctions(h.device)) return false;

    // Publish borrowed handles only after all fallible checks. A failed init
    // can never reach vkDestroyDevice or vkDestroyInstance on caller handles.
    buffers=allocator;
    owner=desc.owner;
    owner->acquireReference();
    instance=h.instance;
    device=h.device;
    queue=desc.queue;
    return true;
}

bool Context::createPipelineCache()
{
    VkPipelineCacheCreateInfo info={};
    info.sType=VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    return checkedOutput(vkCreatePipelineCache(device,&info,nullptr,&pipelineCache),
                         pipelineCache,"create compute pipeline cache");
}

Context::~Context()
{
    PxEndVulkanSceneReuse(*this);
    while(programs)
    {
        Program* item=programs;
        programs=item->next;
        vkDestroyPipeline(device,item->pipeline,nullptr);
        vkDestroyPipelineLayout(device,item->layout,nullptr);
        vkDestroyDescriptorSetLayout(device,item->descriptors,nullptr);
        PX_DELETE(item);
    }
    if(pipelineCache) vkDestroyPipelineCache(device,pipelineCache,nullptr);
    // Each submitting owner waits on its own fence before dropping its reference.
    if(owner)
    {
        owner->release();
        return;
    }
    if(device) vkDestroyDevice(device, NULL);
    if(instance) vkDestroyInstance(instance, NULL);
}

bool Context::init(const PxVulkanContextDesc& desc)
{
    VkApplicationInfo app = {};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pEngineName = "PhysX";
    auto enumerate=reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        vkGetInstanceProcAddr(VK_NULL_HANDLE,"vkEnumerateInstanceVersion"));
    PxU32 loader=0;
    if(!enumerate || !check(enumerate(&loader),"query loader version") || loader<VK_API_VERSION_1_2)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"PhysX requires a Vulkan 1.2 loader");
        return false;
    }
    app.apiVersion = PxMin(loader,PxU32(VK_MAKE_VERSION(1,4,0)));
    VkInstanceCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    const char* layer = "VK_LAYER_KHRONOS_validation";
    ci.enabledLayerCount = desc.enableValidation ? 1u : 0u;
    ci.ppEnabledLayerNames = &layer;
    if(!checkedOutput(vkCreateInstance(&ci, NULL, &instance),instance, "create instance")) return false;

    PxU32 count = 0;
    if(!check(vkEnumeratePhysicalDevices(instance, &count, NULL), "enumerate devices")) return false;
    PxArray<VkPhysicalDevice> devices;
    if(!devices.resize(count)) return false;
    if(count && !check(vkEnumeratePhysicalDevices(instance, &count, devices.begin()), "read devices")) return false;
    VkPhysicalDevice selected = VK_NULL_HANDLE;
    for(PxU32 i=0; i<count; ++i)
    {
        if(desc.deviceIndex != 0xffffffffu && desc.deviceIndex != i) continue;
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devices[i], &props);
        if(props.apiVersion < VK_API_VERSION_1_2 || props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        if(selected && props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) continue;
        PxU32 n = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &n, NULL);
        PxArray<VkQueueFamilyProperties> families;
        if(!families.resize(n)) return false;
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &n, families.begin());
        for(PxU32 j=0; j<n; ++j)
        {
            if(!(families[j].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            selected = devices[i];
            properties = props;
            family = j;
            capabilities.timestampValidBits=families[j].timestampValidBits;
            break;
        }
        if(selected && properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) break;
    }
    if(!selected)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER, PX_FL,
            "Requested hardware device with Vulkan 1.2 compute support was not found");
        return false;
    }
    physical=selected;
    queryCapabilities(app.apiVersion);
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qi = {};
    qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qi.queueFamilyIndex = family;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkDeviceCreateInfo di = {};
    di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline={};
    timeline.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    if(capabilities.supportedFeatures & Feature::eTIMELINE_SEMAPHORE)
    {
        timeline.timelineSemaphore=VK_TRUE;
        capabilities.enabledFeatures|=Feature::eTIMELINE_SEMAPHORE;
    }
    di.pNext=&timeline;
#if defined(VK_VERSION_1_3)
    VkPhysicalDeviceSynchronization2Features sync={};
    sync.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    if(capabilities.supportedFeatures & Feature::eSYNCHRONIZATION_2)
    {
        sync.synchronization2=VK_TRUE;
        timeline.pNext=&sync;
        capabilities.enabledFeatures|=Feature::eSYNCHRONIZATION_2;
    }
#endif
    if(!checkedOutput(vkCreateDevice(selected, &di, NULL, &device),device, "create compute device")) return false;
    if(!loadFunctions(device)) return check(VK_ERROR_FEATURE_NOT_PRESENT,"load queue entry points");
    vkGetDeviceQueue(device, family, 0, &queue);
    return true;
}

bool Context::submit(VkCommandBuffer cmd, VkFence done)
{
    VkSubmitInfo si = {};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    return check(submit(si,done), "submit compute commands");
}

VkResult Context::submit(const VkSubmitInfo& info,VkFence done)
{
    QueueGuard lock(*this);
    return vkQueueSubmit(queue,1,&info,done);
}

#if defined(VK_VERSION_1_3)
VkResult Context::submit(const VkSubmitInfo2& info,VkFence done)
{
    if(!submit2) return VK_ERROR_FEATURE_NOT_PRESENT;
    QueueGuard lock(*this);
    return submit2(queue,1,&info,done);
}
#endif

bool Buffer::create(Context& ctx, VkDeviceSize bytes, bool host, bool indirectDispatch, bool preferCached)
{
    if(!bytes || bytes > ctx.properties.limits.maxStorageBufferRange)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER, PX_FL,
            "Storage buffer exceeds device range (%llu bytes requested, %u available)",
            static_cast<unsigned long long>(bytes), ctx.properties.limits.maxStorageBufferRange);
        return false;
    }
    VkBufferCreateInfo bi = {};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if(indirectDispatch) bi.usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if(handle || ownsStorage() || mapped || size) return false;
    if(!checkedOutput(vkCreateBuffer(ctx.device, &bi, NULL, &handle),handle, "create storage buffer")) return false;
    VkBufferMemoryRequirementsInfo2 request={};
    request.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
    request.buffer=handle;
    VkMemoryDedicatedRequirements dedicated={};
    dedicated.sType=VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
    VkMemoryRequirements2 requirements={};
    requirements.sType=VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    requirements.pNext=&dedicated;
    vkGetBufferMemoryRequirements2(ctx.device,&request,&requirements);
    const VkMemoryRequirements& req=requirements.memoryRequirements;
    const VkMemoryPropertyFlags required = host
        ? VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        : VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo ai = {};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    // CPU reads of write-combined memory can serialize every field load.
    // Bidirectional staging prefers cached memory but never relaxes the
    // host-coherence contract or requires a cached heap on the device.
    ai.memoryTypeIndex=ctx.memory.memoryTypeCount;
    for(PxU32 i=0;i<ctx.memory.memoryTypeCount;++i)
    {
        const VkMemoryPropertyFlags flags=ctx.memory.memoryTypes[i].propertyFlags;
        if(!(req.memoryTypeBits & (1u<<i)) || (flags & required)!=required) continue;
        if(ai.memoryTypeIndex==ctx.memory.memoryTypeCount) ai.memoryTypeIndex=i;
        if(!host || !preferCached) break;
        if(flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
        {
            ai.memoryTypeIndex=i;
            break;
        }
    }
    if(ai.memoryTypeIndex == ctx.memory.memoryTypeCount)
    {
        destroy(ctx.device);
        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "No compatible Vulkan memory type");
        return false;
    }
    VkMemoryDedicatedAllocateInfo dedicatedInfo={};
    if(dedicated.requiresDedicatedAllocation)
    {
        dedicatedInfo.sType=VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dedicatedInfo.buffer=handle;
        ai.pNext=&dedicatedInfo;
    }
    // Only plain, non-dedicated allocations with the same memory type and
    // exact size qualify. Binding at zero preserves all alignment constraints.
    // Exclude every allocation extension, including device address flags.
    const bool reusable=!ai.pNext && !bi.pNext && !bi.flags &&
        !(bi.usage&VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    if(reusable && ctx.buffers.bind)
    {
        owner=&ctx;
        VkMemoryRequirements storage=req;
        storage.memoryTypeBits=1u<<ai.memoryTypeIndex;
        // Contact reports and SIMD packet consumers depend on CPU alignment
        // even when a storage buffer's Vulkan binding needs only four bytes.
        if(host) storage.alignment=PxMax(storage.alignment,VkDeviceSize(16));
        const VkResult result=ctx.buffers.bind(ctx.buffers.user,handle,storage,host,token,mapped);
        if(!check(result,"bind external storage") || !token || bool(mapped)!=host || (size_t(mapped)&15))
        {
            if(result==VK_SUCCESS)
                PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Invalid Vulkan buffer allocator output");
            destroy(ctx.device);
            return false;
        }
    }
    else
    {
        if(reusable && ctx.reuse)
            memory=ctx.reuse->take(req.size,ai.memoryTypeIndex);
        if(!memory)
        {
            VkResult result=vkAllocateMemory(ctx.device,&ai,nullptr,&memory);
            if((result==VK_ERROR_OUT_OF_DEVICE_MEMORY || result==VK_ERROR_OUT_OF_HOST_MEMORY ||
                result==VK_ERROR_TOO_MANY_OBJECTS) && ctx.reuse && ctx.reuse->drain(ctx.device))
            {
                memory=VK_NULL_HANDLE;
                result=vkAllocateMemory(ctx.device,&ai,nullptr,&memory);
            }
            if(!checkedOutput(result,memory,"allocate storage"))
            {
                destroy(ctx.device);
                return false;
            }
        }
        if(!check(vkBindBufferMemory(ctx.device, handle, memory, 0), "bind storage") ||
           (host && !checkedOutput(vkMapMemory(ctx.device, memory, 0, VK_WHOLE_SIZE, 0, &mapped),mapped,"map staging memory")))
        {
            destroy(ctx.device);
            return false;
        }
    }
    // The owning scene or pass pins its context until after destruction.
    // Mark successful bindings only. Rollback always destroys failed buffers.
    owner=&ctx;
    allocation=req.size;
    if(reusable && !token) memoryType=PxU8(ai.memoryTypeIndex);
    if(ctx.profiling)
    {
        profiled=true;
        local=(ctx.memory.memoryTypes[ai.memoryTypeIndex].propertyFlags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)!=0;
        PxMutex::ScopedLock guard(ctx.statsLock);
        auto& stats=ctx.stats;
        if(local) stats.deviceBytes+=allocation;
        if(mapped) stats.mappedBytes+=allocation;
        stats.peakDeviceBytes=PxMax(stats.peakDeviceBytes,stats.deviceBytes);
        stats.peakMappedBytes=PxMax(stats.peakMappedBytes,stats.mappedBytes);
    }
    indirect=indirectDispatch;
    size=bytes;
    return true;
}

void Buffer::destroy(VkDevice device)
{
    if(profiled)
    {
        PxMutex::ScopedLock guard(owner->statsLock);
        if(local) owner->stats.deviceBytes-=allocation;
        if(mapped) owner->stats.mappedBytes-=allocation;
    }
    if(mapped && memory) vkUnmapMemory(device, memory);
    if(handle) vkDestroyBuffer(device, handle, NULL);
    if(token) owner->buffers.release(owner->buffers.user,token);
    if(memory && !(memoryType!=0xff && owner && owner->reuse &&
                   owner->reuse->put(memory,allocation,memoryType)))
        vkFreeMemory(device,memory,nullptr);
    *this = Buffer();
}
} }

void physx::PxResetVulkanComputeStatistics(PxVulkanContext& context)
{
    auto& ctx=static_cast<vk::Context&>(context);
    PxMutex::ScopedLock guard(ctx.statsLock);
    const PxU64 device=ctx.stats.deviceBytes,mapped=ctx.stats.mappedBytes;
    ctx.stats={};
    ctx.stats.deviceBytes=ctx.stats.peakDeviceBytes=device;
    ctx.stats.mappedBytes=ctx.stats.peakMappedBytes=mapped;
}

bool physx::PxBeginVulkanSceneReuse(PxVulkanContext& context,PxU64 byteLimit,PxU32 commandPoolLimit)
{
    auto& ctx=static_cast<vk::Context&>(context);
    if(!byteLimit || commandPoolLimit>192 || ctx.reuse) return false;
    ctx.reuse=PX_NEW(vk::SceneReuse)(byteLimit,commandPoolLimit);
    return ctx.reuse!=nullptr;
}

physx::PxVulkanSceneReuseStatistics physx::PxEndVulkanSceneReuse(PxVulkanContext& context)
{
    auto& ctx=static_cast<vk::Context&>(context);
    if(!ctx.reuse) return {};
    ctx.reuse->drain(ctx.device);
    const PxVulkanSceneReuseStatistics result=ctx.reuse->stats;
    PX_DELETE(ctx.reuse);
    ctx.reuse=nullptr;
    return result;
}

void physx::PxSetVulkanComputeStatisticsEnabled(PxVulkanContext& context,bool enabled)
{
    static_cast<vk::Context&>(context).profiling=enabled;
}

physx::PxVulkanComputeStatistics physx::PxGetVulkanComputeStatistics(PxVulkanContext& context)
{
    auto& c=static_cast<vk::Context&>(context);
    PxMutex::ScopedLock guard(c.statsLock);
    return c.stats;
}

bool physx::PxCopyVulkanComputeIntervals(PxVulkanContext& context,PxU64 first,
                                         PxU32 count,PxVulkanComputeInterval* output)
{
    auto& c=static_cast<vk::Context&>(context);
    PxMutex::ScopedLock guard(c.statsLock);
    const PxU64 end=c.stats.timedSubmissions;
    if(first>end || end-first>c.intervalCount || count>end-first || (count && !output))
        return false;
    for(PxU32 i=0;i<count;++i)
        output[i]=c.intervals[(first+i)%c.intervalCount];
    return true;
}

physx::PxVulkanDevice physx::PxGetVulkanDevice(PxVulkanContext& context)
{
    auto& c=static_cast<vk::Context&>(context);
    return {c.instance,c.physical,c.device,c.family};
}

VkResult physx::PxSubmitVulkan(PxVulkanContext& context,const VkSubmitInfo& info,VkFence fence)
{
    return static_cast<vk::Context&>(context).submit(info,fence);
}

physx::PxVulkanContext* physx::PxCreateVulkanContext(PxFoundation& foundation, const PxVulkanContextDesc& desc)
{
    if(&foundation != PxIsFoundationValid()) return NULL;
    vk::Context* ctx = PX_NEW(vk::Context)();
    if(!ctx) return nullptr;
    if(!ctx->init(desc) || !ctx->createPipelineCache())
    {
        ctx->release();
        return NULL;
    }
    return ctx;
}

physx::PxVulkanDeviceCapabilities physx::PxGetVulkanDeviceCapabilities(PxVulkanContext& context)
{
    return static_cast<vk::Context&>(context).capabilities;
}

#if defined(VK_VERSION_1_3)
VkResult physx::PxSubmitVulkan2(PxVulkanContext& context,const VkSubmitInfo2& info,VkFence fence)
{
    return static_cast<vk::Context&>(context).submit(info,fence);
}
#endif

physx::PxVulkanContext* physx::PxCreateVulkanContextFromDevice(PxFoundation& foundation,
    const PxVulkanExternalDeviceDesc& desc)
{
    return PxCreateVulkanContextFromDeviceWithAllocator(foundation,desc,PxVulkanBufferAllocator{});
}

physx::PxVulkanContext* physx::PxCreateVulkanContextFromDeviceWithAllocator(PxFoundation& foundation,
    const PxVulkanExternalDeviceDesc& desc,const PxVulkanBufferAllocator& allocator)
{
    if(&foundation!=PxIsFoundationValid()) return nullptr;
    vk::Context* ctx=PX_NEW(vk::Context)();
    if(!ctx) return nullptr;
    if(ctx->init(desc,allocator))
    {
        if(ctx->createPipelineCache()) return ctx;
        ctx->release();
        return nullptr;
    }
    ctx->release();
    foundation.error(PxErrorCode::eINVALID_PARAMETER,PX_FL,
        "Invalid external Vulkan device, compute queue family, owner, buffer allocator, API version or enabled features");
    return nullptr;
}
