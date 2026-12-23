// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef TEST_CUDA
#include "extensions/PxCudaHelpersExt.h"
#else
#include "PxVulkanDirectGPUAPI.h"
#endif

namespace sceneread {
constexpr unsigned count=513,bodies=257,fields=5;
constexpr unsigned offsets[]={4,4+7*count,4+10*count,4+13*count,4+16*count};
constexpr unsigned size=8+19*count;
using Index=PxRigidDynamicGPUIndex;
static_assert(sizeof(Index)==4 && sizeof(PxTransform)==28 && sizeof(PxVec3)==12,"direct layout");
struct Results
{
    Index nodes[count];
    float data[size];
};

#ifdef TEST_CUDA
bool read(DeviceContext& ctx,PxScene& scene,Results& result,bool d6=false)
{
    using C=Ext::PxCudaHelpersExt;
    auto* indices=C::allocDeviceBuffer<Index>(ctx,count);
    auto* out=C::allocDeviceBuffer<float>(ctx,size);
    bool ok=indices && out;
    if(ok)
    {
        // Pageable HtoD can return after staging. The SDK reads the
        // indices on its own stream, so complete the producer explicitly.
        auto* pinned=C::allocPinnedHostBuffer<Index>(ctx,count);
        if(!pinned) return false;
        std::memcpy(pinned,result.nodes,sizeof(result.nodes));
        C::copyHToD(ctx,indices,pinned,count);
        {
            PxScopedCudaLock lock(ctx);
            ok=ctx.getCudaContext()->streamSynchronize(nullptr)==0;
        }
        C::freePinnedHostBuffer(ctx,pinned);
        if(d6)
        {
            for(unsigned k=0;k<2;++k)
                ok&=scene.getDirectGPUAPI().getD6JointData(out+offsets[k],indices,
                    PxD6JointGPUAPIReadType::Enum(k),count);
        }
        else
            for(unsigned k=0;k<fields;++k)
                ok&=scene.getDirectGPUAPI().getRigidDynamicData(out+offsets[k],indices,
                    PxRigidDynamicGPUAPIReadType::Enum(k),count);
        C::copyDToH(ctx,result.data,out,size);
    }
    if(out) C::freeDeviceBuffer(ctx,out);
    if(indices) C::freeDeviceBuffer(ctx,indices);
    return ok;
}
#else
struct Allocation
{
    VkDevice device=VK_NULL_HANDLE;
    VkBuffer buffer=VK_NULL_HANDLE;
    VkDeviceMemory memory=VK_NULL_HANDLE;
    void* mapped=nullptr;
    bool init(PxVulkanDevice d,VkDeviceSize bytes,bool host)
    {
        device=d.device;
        VkBufferCreateInfo info={};
        info.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        info.size=bytes;
        if(vkCreateBuffer(device,&info,nullptr,&buffer)!=VK_SUCCESS) return false;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device,buffer,&req);
        VkPhysicalDeviceMemoryProperties props;
        vkGetPhysicalDeviceMemoryProperties(d.physicalDevice,&props);
        const VkMemoryPropertyFlags flags=host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT :
                                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        VkMemoryAllocateInfo alloc={};
        alloc.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize=req.size;
        for(unsigned i=0;i<props.memoryTypeCount;++i)
            if((req.memoryTypeBits&(1u<<i)) && (props.memoryTypes[i].propertyFlags&flags)==flags)
            {
                alloc.memoryTypeIndex=i;
                return vkAllocateMemory(device,&alloc,nullptr,&memory)==VK_SUCCESS &&
                       vkBindBufferMemory(device,buffer,memory,0)==VK_SUCCESS &&
                       (!host || vkMapMemory(device,memory,0,VK_WHOLE_SIZE,0,&mapped)==VK_SUCCESS);
            }
        return false;
    }
    ~Allocation()
    {
        if(mapped) vkUnmapMemory(device,memory);
        if(buffer) vkDestroyBuffer(device,buffer,nullptr);
        if(memory) vkFreeMemory(device,memory,nullptr);
    }
};

struct Client
{
    Allocation indices,data,host;
    VkDevice device=VK_NULL_HANDLE;
    VkCommandPool pool=VK_NULL_HANDLE;
    VkCommandBuffer cmds[3]={};
    VkSemaphore producer=VK_NULL_HANDLE,consumer=VK_NULL_HANDLE;
    VkFence fence=VK_NULL_HANDLE;
    PxVulkanRigidRead request;
    static constexpr unsigned guard=0xcdcdcdcd;
    bool init(DeviceContext& ctx)
    {
        const auto d=PxGetVulkanDevice(ctx);
        device=d.device;
        if(!indices.init(d,4*(count+1),false) || !data.init(d,4*size,false) || !host.init(d,4*(size+count),true))
            return false;
        VkCommandPoolCreateInfo pi={};
        pi.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pi.queueFamilyIndex=d.queueFamily;
        if(vkCreateCommandPool(device,&pi,nullptr,&pool)!=VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo ai={};
        ai.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool=pool;
        ai.commandBufferCount=3;
        if(vkAllocateCommandBuffers(device,&ai,cmds)!=VK_SUCCESS) return false;
        VkSemaphoreCreateInfo si={};
        si.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkFenceCreateInfo fi={};
        fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if(vkCreateSemaphore(device,&si,nullptr,&producer)!=VK_SUCCESS ||
           vkCreateSemaphore(device,&si,nullptr,&consumer)!=VK_SUCCESS ||
           vkCreateFence(device,&fi,nullptr,&fence)!=VK_SUCCESS) return false;
        VkCommandBufferBeginInfo begin={};
        begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if(vkBeginCommandBuffer(cmds[0],&begin)!=VK_SUCCESS) return false;
        const VkBufferCopy input={0,4,4*count};
        vkCmdCopyBuffer(cmds[0],host.buffer,indices.buffer,1,&input);
        vkCmdFillBuffer(cmds[0],data.buffer,0,4*size,guard);
        if(vkEndCommandBuffer(cmds[0])!=VK_SUCCESS || vkBeginCommandBuffer(cmds[1],&begin)!=VK_SUCCESS) return false;
        const VkBufferCopy output={0,4*count,4*size};
        vkCmdCopyBuffer(cmds[1],data.buffer,host.buffer,1,&output);
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmds[1],VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
        request.indices=indices.buffer;
        request.indexOffset=4;
        request.indexBytes=4*(count+1);
        request.data=data.buffer;
        request.dataBytes=4*size;
        request.count=count;
        for(unsigned i=0;i<fields;++i) request.offsets[i]=4*offsets[i];
        request.statusOffset=4;
        if(vkEndCommandBuffer(cmds[1])!=VK_SUCCESS || vkBeginCommandBuffer(cmds[2],&begin)!=VK_SUCCESS) return false;
        const VkBufferCopy payload={4*count,0,4*size};
        vkCmdCopyBuffer(cmds[2],host.buffer,indices.buffer,1,&input);
        vkCmdCopyBuffer(cmds[2],host.buffer,data.buffer,1,&payload);
        return vkEndCommandBuffer(cmds[2])==VK_SUCCESS;
    }

    bool write(DeviceContext& ctx,PxScene& scene,const Results& result,unsigned n,unsigned mask,unsigned status=0)
    {
        auto* words=static_cast<unsigned*>(host.mapped);
        std::memcpy(words,result.nodes,sizeof(result.nodes));
        std::memcpy(words+count,result.data,sizeof(result.data));
        words[count+1]=guard;
        VkSubmitInfo info={};
        info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount=1;
        info.pCommandBuffers=cmds+2;
        info.signalSemaphoreCount=1;
        info.pSignalSemaphores=&producer;
        if(PxSubmitVulkan(ctx,info)!=VK_SUCCESS) return false;
        PxVulkanRigidWrite w;
        w.indices=request.indices;
        w.indexBytes=request.indexBytes;
        w.indexOffset=request.indexOffset;
        w.data=request.data;
        w.dataBytes=request.dataBytes;
        w.count=n;
        w.statusOffset=4;
        w.wait=producer;
        w.signal=consumer;
        PxU32 completion=PX_MAX_U32;
        w.completionStatus=&completion;
        for(unsigned k=0;k<fields;++k) if(mask&(1u<<k)) w.offsets[k]=4*offsets[k];
        const bool success=PxSetVulkanRigidDynamicData(scene,ctx,w);
        if(completion==PX_MAX_U32) return false;
        info.signalSemaphoreCount=0;
        info.pCommandBuffers=cmds+1;
        info.waitSemaphoreCount=1;
        info.pWaitSemaphores=&consumer;
        VkPipelineStageFlags stage=VK_PIPELINE_STAGE_TRANSFER_BIT;
        info.pWaitDstStageMask=&stage;
        if(PxSubmitVulkan(ctx,info,fence)!=VK_SUCCESS ||
           vkWaitForFences(device,1,&fence,VK_TRUE,10000000000ull)!=VK_SUCCESS ||
           vkResetFences(device,1,&fence)!=VK_SUCCESS) return false;
        if(success!=(status==0) || words[count+1]!=status || completion!=status)
        {
            std::fprintf(stderr,"Write status %08x expected %08x\n",words[count+1],status);
            return false;
        }
        return !std::memcmp(words+count,result.data,4) &&
               !std::memcmp(words+count+2,result.data+2,sizeof(result.data)-8);
    }

    bool read(DeviceContext& ctx,PxScene& scene,Results& result,bool async,bool invalid=false,unsigned d6Fields=0)
    {
        std::memcpy(host.mapped,result.nodes,sizeof(result.nodes));
        VkSubmitInfo info={};
        info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount=1;
        info.pCommandBuffers=cmds;
        info.signalSemaphoreCount=1;
        info.pSignalSemaphores=&producer;
        if(PxSubmitVulkan(ctx,info)!=VK_SUCCESS) return false;
        auto r=request;
        r.wait=producer;
        r.signal=async ? consumer : VK_NULL_HANDLE;
        if(d6Fields)
        {
            PxVulkanD6Read d;
            d.indices=r.indices;
            d.indexBytes=r.indexBytes;
            d.indexOffset=r.indexOffset;
            d.data=r.data;
            d.dataBytes=r.dataBytes;
            d.count=r.count;
            for(unsigned k=0;k<2;++k) if(d6Fields&(1u<<k)) d.offsets[k]=r.offsets[k];
            d.statusOffset=r.statusOffset;
            d.wait=r.wait;
            d.signal=r.signal;
            if(PxGetVulkanD6JointData(scene,ctx,d)!=(async || !invalid)) return false;
        }
        else if(PxGetVulkanRigidDynamicData(scene,ctx,r)!=(async || !invalid)) return false;
        info.signalSemaphoreCount=0;
        info.pCommandBuffers=cmds+1;
        info.waitSemaphoreCount=async ? 1u : 0u;
        info.pWaitSemaphores=&consumer;
        VkPipelineStageFlags stage=VK_PIPELINE_STAGE_TRANSFER_BIT;
        info.pWaitDstStageMask=&stage;
        if(PxSubmitVulkan(ctx,info,fence)!=VK_SUCCESS ||
           vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX)!=VK_SUCCESS ||
           vkResetFences(device,1,&fence)!=VK_SUCCESS) return false;
        const auto* raw=static_cast<unsigned*>(host.mapped)+count;
        if(raw[1]!=(invalid ? 1u<<24 : 0u)) return false;
        for(unsigned i=0;i<size;++i)
        {
            bool output=false;
            for(unsigned k=0;k<(d6Fields ? 2u : fields);++k)
                if((!d6Fields || (d6Fields&(1u<<k))) && request.offsets[k]!=VK_WHOLE_SIZE &&
                   i>=offsets[k] && i<offsets[k]+(d6Fields || k ? 3u : 7u)*count) output=true;
            if(i!=1 && (invalid || !output) && raw[i]!=guard) return false;
        }
        std::memcpy(result.data,raw,sizeof(result.data));
        return true;
    }
    ~Client()
    {
        if(pool) vkDestroyCommandPool(device,pool,nullptr);
        if(fence) vkDestroyFence(device,fence,nullptr);
        if(producer) vkDestroySemaphore(device,producer,nullptr);
        if(consumer) vkDestroySemaphore(device,consumer,nullptr);
    }
};
#endif

#ifndef TEST_CUDA
bool edgeCases(PxPhysics& physics,DeviceContext& ctx)
{
    Client client;
    if(!client.init(ctx)) return false;
    Dispatcher dispatcher;
    PxSceneDesc d(physics.getTolerancesScale());
    d.cpuDispatcher=&dispatcher;
    d.filterShader=notifyContacts;
    d.solverType=PxSolverType::eTGS;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    d.gravity=PxVec3(0,-1,0);
    auto* disabled=PxCreateVulkanScene(physics,d,ctx);
    if(!disabled || PxGetVulkanSceneContext(*disabled)!=&ctx ||
       PxGetVulkanRigidDynamicData(*disabled,ctx,client.request)) return false;
    disabled->release();
    d.flags|=PxSceneFlag::eENABLE_BODY_ACCELERATIONS;
    auto* automatic=regressionDevice::independentScene(physics,d);
    if(!automatic) return false;
    auto* device=PxGetVulkanSceneContext(*automatic);
    if(!device || device==&ctx || PxGetVulkanRigidDynamicData(*automatic,ctx,client.request)) return false;
    device->acquireReference();
    {
        Client other;
        Results empty={};
        if(!other.init(*device) || !other.read(*device,*automatic,empty,true,true)) return false;
        automatic->release();
    }
    device->release();
    auto* scene=PxCreateVulkanScene(physics,d,ctx);
    if(!scene) return false;
    Results r={};
    auto hostRejected=[&](PxVulkanRigidRead request) {
        return !PxGetVulkanRigidDynamicData(*scene,ctx,request);
    };
    auto bad=client.request;
    bad.offsets[4]=bad.offsets[0]+4;
    if(!hostRejected(bad)) return false;
    bad=client.request; bad.indexOffset=2;
    if(!hostRejected(bad)) return false;
    bad=client.request; bad.statusOffset=bad.offsets[3];
    if(!hostRejected(bad)) return false;
    bad=client.request; bad.count=PX_MAX_U32;
    if(!hostRejected(bad)) return false;
    bad=client.request; bad.indices=bad.data;
    if(!hostRejected(bad)) return false;
    bad=client.request; bad.signal=client.consumer; bad.statusOffset=VK_WHOLE_SIZE;
    if(!hostRejected(bad)) return false;
    if(!client.read(ctx,*scene,r,true,true)) return false;
    auto* mat=physics.createMaterial(0.5f,0.5f,0);
    auto* shape=physics.createShape(PxSphereGeometry(0.1f),*mat);
    mat->release();
    auto create=[&](float x,bool kin) {
        auto* a=physics.createRigidDynamic(PxTransform(PxVec3(x,2,0)));
        a->attachShape(*shape);
        if(kin) a->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        scene->addActor(*a);
        return a;
    };
    PxRigidDynamic* actors[]={create(1,false),create(3,false),create(5,true),create(7,false)};
    actors[1]->putToSleep();
    actors[0]->setLinearVelocity(PxVec3(0,0.25f,0));
    actors[3]->setAngularVelocity(PxVec3(0,0,0.125f));
    unsigned batches=0;
    auto verify=[&](bool async) {
        for(unsigned i=0;i<count;++i) r.nodes[i]=actors[i%4]->getGPUIndex();
        if(!client.read(ctx,*scene,r,async)) return false;
        for(unsigned i=0;i<count;++i)
        {
            const auto& a=*actors[i%4];
            const PxTransform pose=a.getGlobalPose();
            const PxVec3 v[]={a.getLinearVelocity(),a.getAngularVelocity(),a.getLinearAcceleration(),a.getAngularAcceleration()};
            for(unsigned k=0;k<fields;++k)
            {
                if(client.request.offsets[k]==VK_WHOLE_SIZE) continue;
                const unsigned n=k ? 3 : 7;
                float wanted[7];
                if(k) std::memcpy(wanted,v+k-1,12);
                else std::memcpy(wanted,&pose,28);
                for(unsigned j=0;j<n;++j)
                {
                    const float got=r.data[offsets[k]+n*i+j];
                    if(!(PxAbs(got-wanted[j])<=(k ? 0.f : 1.e-6f)))
                    {
                        std::fprintf(stderr,"read batch %u body %u field %u/%u: %.9g != %.9g\n",
                            batches,i,k,j,got,wanted[j]);
                        return false;
                    }
                }
            }
        }
        ++batches;
        return true;
    };
    if(!verify(false)) return false;
    actors[2]->setKinematicTarget(PxTransform(PxVec3(6,1,0)));
    scene->simulate(1.f/64);
    if(!hostRejected(client.request) || !scene->fetchResults(true) || !verify(true)) return false;
    actors[0]->setGlobalPose(PxTransform(PxVec3(2,0,0),PxQuat(0.5f,PxVec3(1,0,0))));
    actors[0]->setCMassLocalPose(PxTransform(PxVec3(0.25f,0,0),PxQuat(0.125f,PxVec3(0,1,0))));
    actors[1]->setLinearVelocity(PxVec3(0,0,-1));
    actors[3]->putToSleep();
    if(!verify(false)) return false;
    auto all=client.request;
    for(unsigned k=0;k<fields;++k)
    {
        client.request=all;
        for(unsigned j=0;j<fields;++j) if(j!=k) client.request.offsets[j]=VK_WHOLE_SIZE;
        if(!verify(k%2==0)) return false;
    }
    client.request=all;
    scene->simulate(1.f/64);
    if(!scene->fetchResults(true) || !verify(true)) return false;
    const Index old=actors[0]->getGPUIndex();
    actors[0]->release();
    r.nodes[count-1]=old;
    if(!client.read(ctx,*scene,r,false,true)) return false;
    actors[0]=create(9,false);
    shape->release();
    if(!verify(false)) return false;
    r.nodes[count-1]=PX_MAX_U32;
    if(!client.read(ctx,*scene,r,true,true) || !verify(true)) return false;
    for(auto* actor:actors) actor->release();
    scene->release();
    std::printf("Scene rigid read: %u batches, sleep, kinematics, edits, removal, atomic rejection and recovery passed\n",batches);
    return true;
}
#endif

bool test(PxPhysics& physics,DeviceContext& ctx,FILE* trace,PxSolverType::Enum solver)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=notifyContacts;
    desc.solverType=solver;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_BODY_ACCELERATIONS|PxSceneFlag::eDISABLE_SLEEPING;
    desc.gravity=PxVec3(0,-9.81f,0);
#ifdef TEST_CUDA
    desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
    desc.cudaContextManager=&ctx;
    auto* scene=physics.createScene(desc);
#else
    Client client;
    if(!client.init(ctx)) return false;
    auto* scene=PxCreateVulkanScene(physics,desc,ctx);
#endif
    if(!scene) return false;
    auto* mat=physics.createMaterial(0.5f,0.5f,0);
    auto* shape=physics.createShape(PxSphereGeometry(0.1f),*mat);
    mat->release();
    PxRigidDynamic* actors[bodies];
    Results r={};
    for(unsigned i=0;i<bodies;++i)
    {
        auto* a=actors[i]=physics.createRigidDynamic(PxTransform(PxVec3(float(i%17),float(i/17),0),
            PxQuat(0.02f*float(i%13),PxVec3(0,1,0))));
        a->attachShape(*shape);
        a->setCMassLocalPose(PxTransform(PxVec3(0.01f,-0.04f,0),PxQuat(0.15f,PxVec3(1,0,0))));
        a->setLinearVelocity(PxVec3(0.1f,float(i%11)*0.015f,-0.2f));
        a->setAngularVelocity(PxVec3(0.25f,0,0.5f));
        scene->addActor(*a);
    }
    shape->release();
    for(unsigned frame=0;frame<4;++frame)
    {
        scene->simulate(1.f/64);
        if(!scene->fetchResults(true)) return false;
        for(unsigned i=0;i<count;++i) r.nodes[i]=actors[(i*101+frame)%bodies]->getGPUIndex();
#ifdef TEST_CUDA
        if(!read(ctx,*scene,r)) return false;
#else
        if(!client.read(ctx,*scene,r,frame%2!=0)) return false;
#endif
        for(unsigned i=0;i<count;++i)
        {
            std::fprintf(trace,"dr %u %u %u",unsigned(solver),frame,i);
            for(unsigned k=0;k<fields;++k)
            {
                const unsigned n=k ? 3 : 7;
                for(unsigned j=0;j<n;++j) std::fprintf(trace," %.9g",r.data[offsets[k]+i*n+j]);
            }
            std::fputc('\n',trace);
        }
    }
    for(auto* a:actors) a->release();
    scene->release();
    return true;
}
}
