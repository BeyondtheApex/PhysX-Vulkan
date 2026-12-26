// SPDX-License-Identifier: Apache-2.0
// A PhysX step followed by asynchronous Direct pose acquisition and an
// application-owned GPU consumer. Each batch pays for its last completion.
// The batch is checked only after the measured work has drained.
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include "RegressionAllocation.h"
#endif
#include "Bench.h"
#include <atomic>
#include <fstream>
#include <string>
#include <cmath>

using namespace physx;
namespace {
static_assert(sizeof(PxTransform)==28 && sizeof(PxU32)==4,"Direct records");
using Read=PxRigidDynamicGPUAPIReadType;

struct Errors : PxDefaultErrorCallback
{
    std::atomic<bool> failed{false};
    void reportError(PxErrorCode::Enum code,const char* msg,const char* file,int line) override
    {
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        PxDefaultErrorCallback::reportError(code,msg,file,line);
    }
};

constexpr PxU32 slots=3;
constexpr float dt=1.f/64.f;

bool loadImage(const wchar_t* name,std::vector<PxU32>& words,size_t& bytes)
{
    wchar_t exe[32768];
    const DWORD length=GetModuleFileNameW(nullptr,exe,32768);
    if(!length || length>=32768) return false;
    const std::wstring path(exe,length);
    const auto file=path.substr(0,path.find_last_of(L"\\/")+1)+name;
    std::ifstream stream(file.c_str(),std::ios::binary|std::ios::ate);
    if(!stream || stream.tellg()<=0 || stream.tellg()>16*1024*1024) return false;
    bytes=size_t(stream.tellg());
    words.assign(bytes/4+1,0); // PTX requires a trailing zero byte.
    return bool(stream.seekg(0).read(reinterpret_cast<char*>(words.data()),std::streamsize(bytes)));
}

struct Layout
{
    const PxU32 n,stride,batch;
    explicit Layout(PxU32 count):n(count),stride(12*n+1),batch(PxMin(64u,(64u<<20)/(4*stride))) {}
};

#ifdef TEST_CUDA
using Context=PxCudaContextManager;
struct Chain : Layout
{
    using C=Ext::PxCudaHelpersExt;
    Context& ctx;
    PxU32* indices=nullptr;
    PxTransform* poses=nullptr;
    PxU32* matrices=nullptr;
    CUevent ready[slots]={},done[slots]={};
    bool busy[slots]={};
    CUmodule module=nullptr;
    CUfunction kernel=nullptr;
    CUstream work=nullptr;
    std::vector<PxU32> host;
    Chain(Context& c,PxU32 count):Layout(count),ctx(c),host(stride*batch) {}
    ~Chain()
    {
        {
            PxScopedCudaLock lock(ctx);
            auto* d=ctx.getCudaContext();
            for(unsigned k=0;k<slots;++k)
                if(busy[k]) d->eventSynchronize(ready[k]);
            if(work) d->streamSynchronize(work);
            for(unsigned k=0;k<slots;++k)
            {
                if(done[k]) d->eventDestroy(done[k]);
                if(ready[k]) d->eventDestroy(ready[k]);
            }
            if(work) d->streamDestroy(work);
            if(module) d->moduleUnload(module);
        }
        C::freeDeviceBuffer(ctx,matrices);
        C::freeDeviceBuffer(ctx,poses);
        C::freeDeviceBuffer(ctx,indices);
    }
    bool init(const PxU32* ids)
    {
        std::vector<PxU32> data;
        size_t bytes=0;
        if(!loadImage(L"Animation.ptx",data,bytes)) return false;
        indices=C::allocDeviceBuffer<PxU32>(ctx,n);
        poses=C::allocDeviceBuffer<PxTransform>(ctx,n*slots);
        matrices=C::allocDeviceBuffer<PxU32>(ctx,stride*batch);
        PxScopedCudaLock lock(ctx);
        auto* d=ctx.getCudaContext();
        if(!indices || !poses || !matrices ||
           d->moduleLoadDataEx(&module,data.data(),0,nullptr,nullptr) ||
           d->moduleGetFunction(&kernel,module,"animate") ||
           d->streamCreate(&work,1) ||
           d->memcpyHtoD(reinterpret_cast<CUdeviceptr>(indices),ids,4*n) ||
           d->streamSynchronize(nullptr)) return false;
        for(unsigned k=0;k<slots;++k)
            if(d->eventCreate(&ready[k],2) || d->eventCreate(&done[k],2)) return false;
        return true;
    }
    bool wait(PxU32 k)
    {
        if(!busy[k]) return true;
        PxScopedCudaLock lock(ctx);
        if(ctx.getCudaContext()->eventSynchronize(done[k])) return false;
        busy[k]=false;
        return true;
    }
    bool step(PxScene& scene,PxU32 frame)
    {
        PxU32 k=frame%slots,count=n;
        auto* src=poses+k*n;
        auto* dst=matrices+frame*stride;
        if(!wait(k) || !scene.getDirectGPUAPI().getRigidDynamicData(src,indices,Read::eGLOBAL_POSE,n,nullptr,ready[k])) return false;
        busy[k]=true;
        PxScopedCudaLock lock(ctx);
        auto* d=ctx.getCudaContext();
        void* args[]={&src,&dst,&count};
        return !d->streamWaitEvent(work,ready[k],0) &&
               !d->launchKernel(kernel,(n+127)/128,1,1,128,1,1,0,work,args,nullptr,__FILE__,__LINE__) &&
               !d->eventRecord(done[k],work);
    }
    const PxU32* download(PxU32 frames)
    {
        PxScopedCudaLock lock(ctx);
        return ctx.getCudaContext()->memcpyDtoH(host.data(),reinterpret_cast<CUdeviceptr>(matrices),4*frames*stride)
            ?nullptr:host.data();
    }
};
#else
using Context=PxVulkanContext;
struct Chain : Layout
{
    Context& ctx;
    const VkDevice device;
    RegressionAllocation indices,poses,matrices,host;
    VkShaderModule module=VK_NULL_HANDLE;
    VkDescriptorSetLayout layout=VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout=VK_NULL_HANDLE;
    VkPipeline pipeline=VK_NULL_HANDLE;
    VkDescriptorPool descriptors=VK_NULL_HANDLE;
    VkDescriptorSet set=VK_NULL_HANDLE;
    VkCommandPool pool=VK_NULL_HANDLE;
    VkCommandBuffer transfer=VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> work;
    VkFence done[slots]={};
    VkSemaphore ready[slots]={};
    bool busy[slots]={};
    bool untracked=false;
    struct Params { PxU32 count,src,dst; };
    Chain(Context& c,PxU32 count):Layout(count),ctx(c),device(PxGetVulkanDevice(c).device),work(batch) {}
    ~Chain()
    {
        if(untracked || busy[0] || busy[1] || busy[2]) vkDeviceWaitIdle(device);
        for(unsigned k=0;k<slots;++k)
        {
            vkDestroySemaphore(device,ready[k],nullptr);
            vkDestroyFence(device,done[k],nullptr);
        }
        vkDestroyCommandPool(device,pool,nullptr);
        vkDestroyDescriptorPool(device,descriptors,nullptr);
        vkDestroyPipeline(device,pipeline,nullptr);
        vkDestroyPipelineLayout(device,pipelineLayout,nullptr);
        vkDestroyDescriptorSetLayout(device,layout,nullptr);
        vkDestroyShaderModule(device,module,nullptr);
    }
    bool program()
    {
        std::vector<PxU32> code;
        size_t bytes=0;
        if(!loadImage(L"Animation.spv",code,bytes) || bytes%4) return false;
        VkShaderModuleCreateInfo sm={};
        sm.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm.codeSize=bytes;
        sm.pCode=code.data();
        if(vkCreateShaderModule(device,&sm,nullptr,&module)!=VK_SUCCESS) return false;
        const auto type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        const auto stage=VK_SHADER_STAGE_COMPUTE_BIT;
        const VkDescriptorSetLayoutBinding bindings[]={{0,type,1,stage,nullptr},{1,type,1,stage,nullptr}};
        VkDescriptorSetLayoutCreateInfo ds={};
        ds.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ds.bindingCount=2;
        ds.pBindings=bindings;
        if(vkCreateDescriptorSetLayout(device,&ds,nullptr,&layout)!=VK_SUCCESS) return false;
        const VkPushConstantRange range={stage,0,sizeof(Params)};
        VkPipelineLayoutCreateInfo pl={};
        pl.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl.setLayoutCount=1;
        pl.pSetLayouts=&layout;
        pl.pushConstantRangeCount=1;
        pl.pPushConstantRanges=&range;
        if(vkCreatePipelineLayout(device,&pl,nullptr,&pipelineLayout)!=VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci={};
        ci.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.layout=pipelineLayout;
        ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage=stage;
        ci.stage.module=module;
        ci.stage.pName="main";
        if(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&pipeline)!=VK_SUCCESS) return false;
        const VkDescriptorPoolSize size={type,2};
        VkDescriptorPoolCreateInfo dp={};
        dp.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp.maxSets=1;
        dp.poolSizeCount=1;
        dp.pPoolSizes=&size;
        if(vkCreateDescriptorPool(device,&dp,nullptr,&descriptors)!=VK_SUCCESS) return false;
        VkDescriptorSetAllocateInfo sa={};
        sa.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        sa.descriptorPool=descriptors;
        sa.descriptorSetCount=1;
        sa.pSetLayouts=&layout;
        if(vkAllocateDescriptorSets(device,&sa,&set)!=VK_SUCCESS) return false;
        const VkDescriptorBufferInfo info[]={{poses.buffer,0,VK_WHOLE_SIZE},{matrices.buffer,0,VK_WHOLE_SIZE}};
        VkWriteDescriptorSet writes[2]={};
        for(unsigned j=0;j<2;++j)
        {
            writes[j].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[j].dstSet=set;
            writes[j].dstBinding=j;
            writes[j].descriptorType=type;
            writes[j].descriptorCount=1;
            writes[j].pBufferInfo=info+j;
        }
        vkUpdateDescriptorSets(device,2,writes,0,nullptr);
        return true;
    }
    static void barrier(VkCommandBuffer cmd,VkPipelineStageFlags src,VkAccessFlags from,
                        VkPipelineStageFlags dst,VkAccessFlags to)
    {
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=from;
        b.dstAccessMask=to;
        vkCmdPipelineBarrier(cmd,src,dst,0,1,&b,0,nullptr,0,nullptr);
    }
    bool wait(PxU32 k)
    {
        if(!busy[k]) return true;
        if(vkWaitForFences(device,1,&done[k],VK_TRUE,UINT64_MAX)!=VK_SUCCESS) return false;
        busy[k]=false;
        return true;
    }
    bool submit(VkCommandBuffer cmd,PxU32 k,bool consume)
    {
        const VkPipelineStageFlags stage=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        VkSubmitInfo info={};
        info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount=1;
        info.pCommandBuffers=&cmd;
        info.waitSemaphoreCount=consume?1u:0u;
        info.pWaitSemaphores=&ready[k];
        info.pWaitDstStageMask=&stage;
        if(vkResetFences(device,1,&done[k])!=VK_SUCCESS ||
           PxSubmitVulkan(ctx,info,done[k])!=VK_SUCCESS) return false;
        untracked=false;
        busy[k]=true;
        return true;
    }
    bool init(const PxU32* ids)
    {
        const auto d=PxGetVulkanDevice(ctx);
        if(!indices.init(d,4*n,false) || !poses.init(d,4*(7*n+1)*slots,false) ||
           !matrices.init(d,4*batch*stride,false) || !host.init(d,4*batch*stride,true) ||
           !program()) return false;
        VkSemaphoreCreateInfo si={};
        si.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkFenceCreateInfo fi={};
        fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        for(unsigned k=0;k<slots;++k)
            if(vkCreateSemaphore(device,&si,nullptr,&ready[k])!=VK_SUCCESS ||
               vkCreateFence(device,&fi,nullptr,&done[k])!=VK_SUCCESS) return false;
        VkCommandPoolCreateInfo pi={};
        pi.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pi.queueFamilyIndex=d.queueFamily;
        pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if(vkCreateCommandPool(device,&pi,nullptr,&pool)!=VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo ai={};
        ai.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool=pool;
        ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount=1;
        if(vkAllocateCommandBuffers(device,&ai,&transfer)!=VK_SUCCESS) return false;
        ai.commandBufferCount=batch;
        if(vkAllocateCommandBuffers(device,&ai,work.data())!=VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi={};
        bi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if(vkBeginCommandBuffer(transfer,&bi)!=VK_SUCCESS) return false;
        std::memcpy(host.mapped,ids,4*n);
        const VkBufferCopy copy={0,0,4*n};
        vkCmdCopyBuffer(transfer,host.buffer,indices.buffer,1,&copy);
        barrier(transfer,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT);
        if(vkEndCommandBuffer(transfer)!=VK_SUCCESS || !submit(transfer,0,false) || !wait(0)) return false;
        for(PxU32 f=0;f<batch;++f)
        {
            const auto cmd=work[f];
            if(vkBeginCommandBuffer(cmd,&bi)!=VK_SUCCESS) return false;
            const Params p={n,(f%slots)*(7*n+1),f*stride};
            vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipelineLayout,0,1,&set,0,nullptr);
            vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
            vkCmdDispatch(cmd,(n+127)/128,1,1);
            if(vkEndCommandBuffer(cmd)!=VK_SUCCESS) return false;
        }
        return true;
    }
    bool step(PxScene& scene,PxU32 frame)
    {
        const PxU32 k=frame%slots;
        if(!wait(k)) return false;
        PxVulkanRigidRead r;
        r.count=n;
        r.indices=indices.buffer;
        r.indexBytes=4*n;
        r.data=poses.buffer;
        r.dataBytes=4*slots*(7*n+1);
        r.offsets[Read::eGLOBAL_POSE]=4*k*(7*n+1);
        r.statusOffset=r.offsets[Read::eGLOBAL_POSE]+28*n;
        r.signal=ready[k];
        if(!PxGetVulkanRigidDynamicData(scene,ctx,r)) return false;
        untracked=true;
        return submit(work[frame],k,true);
    }
    const PxU32* download(PxU32 frames)
    {
        VkCommandBufferBeginInfo bi={};
        bi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if(vkResetCommandBuffer(transfer,0)!=VK_SUCCESS ||
           vkBeginCommandBuffer(transfer,&bi)!=VK_SUCCESS) return nullptr;
        barrier(transfer,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
        const VkBufferCopy copy={0,0,4*frames*stride};
        vkCmdCopyBuffer(transfer,matrices.buffer,host.buffer,1,&copy);
        barrier(transfer,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
        if(vkEndCommandBuffer(transfer)!=VK_SUCCESS || !submit(transfer,0,false) || !wait(0)) return nullptr;
        return static_cast<const PxU32*>(host.mapped);
    }
};
#endif

// Match RigidBench::boxes(...,true) exactly, including actor insertion order.
struct Stack
{
    PxU32 width;
    PxU32 changedFrames=0;
    float firstUpperDrop=0;
    std::vector<PxU32> previous;
    float minY=0,maxY=0,lowest=PX_MAX_F32,highest=-PX_MAX_F32;
    double sumY=0,maxOrthogonalError=0,maxDetError=0,minSupport=1.e100;
    explicit Stack(PxU32 n):width(PxU32(std::ceil(std::sqrt(double(n)/10)))) {}
    PxVec3 initial(PxU32 i) const
    {
        const PxU32 column=i/10;
        return PxVec3(float(column%width)*1.25f,.5f+float(i%10),float(column/width)*1.25f);
    }
    bool validate(const PxU32* record,PxU32 n,PxU32 frame)
    {
        // Compare complete matrix frames outside timing, including batch
        // boundaries. A supported but stale stream can look orthonormal.
        if(frame && std::memcmp(previous.data(),record,12*n*sizeof(PxU32))) ++changedFrames;
        previous.assign(record,record+12*n);
        minY=PX_MAX_F32;
        maxY=-PX_MAX_F32;
        sumY=0;
        for(PxU32 j=0;j<n;++j)
        {
            const PxU32 actor=n-1-j;
            float m[12];
            std::memcpy(m,record+12*j,sizeof(m));
            for(float x:m) if(!std::isfinite(x))
            {
                std::printf("Nonfinite stack matrix frame=%u actor=%u\n",frame,actor);
                return false;
            }
            const PxVec3 pos(m[3],m[7],m[11]);
            // At the second physical step no center can legitimately have
            // exchanged a layer or column with a neighbor.
            if(pos.y<=0 || (!frame && (pos-initial(actor)).magnitudeSquared()>=.25f))
            {
                std::printf("Invalid stack position frame=%u actor=%u xyz=%.9g,%.9g,%.9g\n",
                            frame,actor,pos.x,pos.y,pos.z);
                return false;
            }
            if(!frame && actor%10!=0)
                firstUpperDrop=PxMax(firstUpperDrop,initial(actor).y-pos.y);
            if(!frame && actor%10==0)
            {
                // Direct GPU scenes suppress contact notifications. Compare
                // every bottom box against free fall at physical step two.
                // Semi-implicit integration would fall even farther.
                constexpr double freeY=.5-.5*9.81*(2.0/60)*(2.0/60);
                minSupport=PxMin(minSupport,double(pos.y)-freeY);
                if(minSupport<.001)
                {
                    std::printf("Missing support actor=%u y=%.9g freeY=%.9g\n",actor,pos.y,freeY);
                    return false;
                }
            }
            minY=PxMin(minY,pos.y);
            maxY=PxMax(maxY,pos.y);
            sumY+=pos.y;
            for(unsigned a=0;a<3;++a) for(unsigned b=0;b<=a;++b)
            {
                double dot=0;
                for(unsigned k=0;k<3;++k) dot+=double(m[4*a+k])*m[4*b+k];
                maxOrthogonalError=PxMax(maxOrthogonalError,std::abs(dot-(a==b?1.0:0.0)));
            }
            const double det=m[0]*(double(m[5])*m[10]-double(m[6])*m[9])
                            -m[1]*(double(m[4])*m[10]-double(m[6])*m[8])
                            +m[2]*(double(m[4])*m[9]-double(m[5])*m[8]);
            maxDetError=PxMax(maxDetError,std::abs(det-1.0));
            if(maxOrthogonalError>.0002 || maxDetError>.0002)
            {
                std::printf("Invalid stack rotation frame=%u actor=%u orth=%.9g det=%.9g\n",
                            frame,actor,maxOrthogonalError,det);
                return false;
            }
        }
        lowest=PxMin(lowest,minY);
        highest=PxMax(highest,maxY);
        return true;
    }
};

struct World
{
    PxScene* scene=nullptr;
    PxMaterial* mat=nullptr;
    PxRigidStatic* floor=nullptr;
    std::vector<PxRigidDynamic*> bodies;
    ~World()
    {
        for(auto*& actor:bodies) PX_RELEASE(actor);
        PX_RELEASE(floor);
        PX_RELEASE(mat);
        PX_RELEASE(scene);
    }
};

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,const bench::Options& o)
{
    const PxU32 n=o.count;
    const bool stack=!std::strcmp(o.scene,"animstack");
    Stack stats(n);
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_DIRECT_GPU_API|PxSceneFlag::eDISABLE_SLEEPING;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=o.tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.gravity=PxVec3(0,stack?-9.81f:0.f,0);
    if(stack) desc.flags|=PxSceneFlag::eENABLE_PCM;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
    w.mat=stack?sdk.createMaterial(.6f,.5f,.1f):sdk.createMaterial(.2f,.1f,0);
    if(!w.mat || !w.scene) return false;
    if(stack)
    {
        w.floor=sdk.createRigidStatic(PxTransform(0,-.5f,0));
        const float span=1.25f*float(stats.width)+4.f;
        if(!w.floor || !PxRigidActorExt::createExclusiveShape(*w.floor,PxBoxGeometry(span,.5f,span),*w.mat)
           || !w.scene->addActor(*w.floor)) return false;
    }
    w.bodies.resize(n);
    for(PxU32 i=0;i<n;++i)
    {
        const PxVec3 pos=stack?stats.initial(i):PxVec3(float(i%256),0,float(i/256));
        auto* b=w.bodies[i]=sdk.createRigidDynamic(PxTransform(pos));
        if(!b) return false;
        if(stack)
        {
            if(!PxRigidActorExt::createExclusiveShape(*b,PxBoxGeometry(.5f,.5f,.5f),*w.mat)) return false;
            b->setMass(1.f);
            b->setMassSpaceInertiaTensor(PxVec3(1.f/6.f));
        }
        else
        {
            if(!PxRigidActorExt::createExclusiveShape(*b,PxSphereGeometry(.125f),*w.mat)) return false;
            b->setLinearDamping(0);
            b->setAngularDamping(0);
            b->setLinearVelocity(PxVec3(0,1,0));
            b->setAngularVelocity(PxVec3(0,(i&1)?-.5f:.5f,0));
        }
        if(!w.scene->addActor(*b)) return false;
    }
    auto advance=[&]() {
        PxU32 error=0;
        return w.scene->simulate(stack?1.f/60.f:dt) && w.scene->fetchResults(true,&error) && !error;
    };
    if(!advance()) return false;
    std::vector<PxU32> ids(n);
    for(PxU32 i=0;i<n;++i)
    {
        const auto id=w.bodies[i]->getGPUIndex();
        if(id==PX_MAX_U32) return false;
        ids[n-1-i]=id;
    }
    Chain chain(ctx,n);
    if(!chain.init(ids.data())) { std::puts("Animation consumer initialization failed"); return false; }
    bench::Timer timer(o);
    double maxRotationError=0;
    PxU32 checked=0,batches=0;
    while(checked<o.warmup+o.frames)
    {
        const PxU32 end=checked<o.warmup?o.warmup:o.warmup+o.frames;
        const PxU32 frames=PxMin(end-checked,chain.batch);
        for(PxU32 f=0;f<frames;++f)
        {
            timer.begin(ctx);
            if(!advance() || !chain.step(*w.scene,f)) return false;
            if(f+1==frames)
                for(PxU32 k=0;k<slots;++k) if(!chain.wait(k)) return false;
            timer.end();
        }
        // Batch validation consumes every generated matrix, including warmup.
        // Pure translation in exact binary steps checks both frame and actor.
        const auto* data=chain.download(frames);
        if(!data) return false;
        for(PxU32 f=0;f<frames;++f)
        {
            const PxU32 frame=checked+f;
            const auto* record=data+f*chain.stride;
            if(record[12*n])
            {
                std::printf("Direct read failed frame=%u status=%u\n",frame,record[12*n]);
                return false;
            }
            if(stack)
            {
                if(!stats.validate(record,n,frame)) return false;
                continue;
            }
            const double t=double(frame+2)*dt;
            const double c=std::cos(t*.5),sine=std::sin(t*.5);
            for(PxU32 j=0;j<n;++j)
            {
                const PxU32 i=n-1-j;
                const double s=(i&1)?-sine:sine;
                const double expected[]={c,0,s,double(i%256),0,1,0,t,-s,0,c,double(i/256)};
                float actual[12];
                std::memcpy(actual,record+12*j,sizeof(actual));
                for(PxU32 v=0;v<12;++v)
                {
                    const double delta=std::abs(actual[v]-expected[v]);
                    if(!std::isfinite(delta) || delta>((v%4==3)?0.0:0.0002))
                    {
                        std::printf("Matrix mismatch frame=%u actor=%u element=%u actual=%.9g expected=%.9g\n",
                                    frame,i,v,actual[v],expected[v]);
                        return false;
                    }
                    maxRotationError=PxMax(maxRotationError,delta);
                }
            }
        }
        checked+=frames;
        ++batches;
    }
    timer.report(ctx,o);
    std::printf("STATE bodies=%u slots=%u batch_limit=%u batches=%u checked_requests=%u checked_matrices=%llu "
                "pose_B=%u matrix_B=%u validation_download_B=%llu ",
                n,slots,chain.batch,batches,checked,1ull*n*checked,28*n,48*n,4ull*checked*chain.stride);
    if(stack)
        std::printf("steps=%u minY=%.9g maxY=%.9g sumY=%.12g lowestY=%.9g highestY=%.9g "
                    "max_orth_error=%.9g max_det_error=%.9g min_support_m=%.12g changed_frames=%u first_upper_drop_m=%.9g\n",
                    checked+1,stats.minY,stats.maxY,stats.sumY,stats.lowest,stats.highest,
                    stats.maxOrthogonalError,stats.maxDetError,stats.minSupport,stats.changedFrames,stats.firstUpperDrop);
    else std::printf("max_rotation_error=%.9g\n",maxRotationError);
    return true;
}
}

int main(int argc,char** argv)
{
    bench::Options o;
    if(!o.parse(argc,argv) || (std::strcmp(o.scene,"animation") && std::strcmp(o.scene,"animstack")) || o.count>50000) return 2;
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    struct Hook final : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* ctx=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=ctx && ctx->contextIsValid();
#else
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    bool ok=ctx!=nullptr;
    if(ok)
    {
        regressionDevice::report(*ctx);
        if(o.diag || o.check) PxSetVulkanComputeStatisticsEnabled(*ctx,true);
    }
#endif
    ok=ok && sdk && cpu && run(*sdk,*ctx,*cpu,o);
#ifndef TEST_CUDA
    if(ctx && (o.diag || o.check))
    {
        const auto stats=PxGetVulkanComputeStatistics(*ctx);
        PxSetVulkanComputeStatisticsEnabled(*ctx,false);
        std::printf("Released device_B=%llu mapped_B=%llu\n",
                    (unsigned long long)stats.deviceBytes,(unsigned long long)stats.mappedBytes);
        if(stats.deviceBytes || stats.mappedBytes) ok=false;
    }
#endif
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    foundation->release();
    return ok && !errors.failed?0:1;
}
