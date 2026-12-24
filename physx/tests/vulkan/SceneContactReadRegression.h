// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneReadRegression.h"

namespace scenecontacts {
constexpr unsigned active=320,capacity=383;

struct Edit : PxContactModifyCallback
{
    unsigned calls=0;
    void onContactModify(PxContactModifyPair* pairs,PxU32 count) override
    {
        calls+=count;
        for(unsigned i=0;i<count;++i)
            for(unsigned j=0;j<pairs[i].contacts.size();++j)
            {
                pairs[i].contacts.setTargetVelocity(j,PxVec3(0.125f,0,0));
                pairs[i].contacts.setMaxImpulse(j,0.25f);
            }
    }
};

struct Record
{
    PxContactPatch patch;
    PxFrictionPatch friction;
    PxVec3 points[6];
    float distance[6],force[6];
    PxU32 faces[6];
    PxVec3 target[6];
    float limit[6];
    PxU32 refs[2];
    unsigned count,orientation;
    bool seen;
};

#ifdef TEST_CUDA
struct Client
{
    using C=Ext::PxCudaHelpersExt;
    PxGpuContactPair* pairs=nullptr;
    PxU32* size=nullptr;
    DeviceContext* context=nullptr;
    bool init(DeviceContext& ctx)
    {
        context=&ctx;
        pairs=C::allocDeviceBuffer<PxGpuContactPair>(ctx,capacity);
        size=C::allocDeviceBuffer<PxU32>(ctx,1);
        return pairs && size;
    }
    bool read(DeviceContext& ctx,PxScene& scene,std::vector<PxGpuContactPair>& out,unsigned,bool mixed)
    {
        if(!scene.getDirectGPUAPI().copyContactData(pairs,size,capacity)) return false;
        PxU32 n=PX_MAX_U32;
        C::copyDToH(ctx,&n,size,1);
        if(n!=active-(mixed ? 128u : 0u)) { std::fprintf(stderr,"CUDA contact pairs %u\n",n); return false; }
        out.resize(n);
        C::copyDToH(ctx,out.data(),pairs,n);
        return true;
    }
    template<class T> void get(T& value,const void* src)
    {
        C::copyDToH(*context,&value,static_cast<const T*>(src),1);
    }
    ~Client()
    {
        if(pairs) C::freeDeviceBuffer(*context,pairs);
        if(size) C::freeDeviceBuffer(*context,size);
    }
};
#else
// Application-side pipeline. Only Vulkan and installed public headers.
struct Consumer
{
    VkDevice device=VK_NULL_HANDLE;
    VkDescriptorSetLayout layout=VK_NULL_HANDLE;
    VkDescriptorPool pool=VK_NULL_HANDLE;
    VkDescriptorSet set=VK_NULL_HANDLE;
    VkPipelineLayout binding=VK_NULL_HANDLE;
    VkPipeline pipeline=VK_NULL_HANDLE;
    bool init(VkDevice d,VkBuffer input,VkBuffer output)
    {
        device=d;
        VkDescriptorSetLayoutBinding slots[2]={};
        for(unsigned i=0;i<2;i++) slots[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li={};
        li.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount=2;
        li.pBindings=slots;
        if(vkCreateDescriptorSetLayout(d,&li,nullptr,&layout)!=VK_SUCCESS) return false;
        const VkDescriptorPoolSize size={VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2};
        VkDescriptorPoolCreateInfo pi={};
        pi.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pi.maxSets=pi.poolSizeCount=1;
        pi.pPoolSizes=&size;
        if(vkCreateDescriptorPool(d,&pi,nullptr,&pool)!=VK_SUCCESS) return false;
        VkDescriptorSetAllocateInfo ai={};
        ai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool=pool;
        ai.descriptorSetCount=1;
        ai.pSetLayouts=&layout;
        if(vkAllocateDescriptorSets(d,&ai,&set)!=VK_SUCCESS) return false;
        VkDescriptorBufferInfo buffers[]={{input,0,VK_WHOLE_SIZE},{output,0,VK_WHOLE_SIZE}};
        VkWriteDescriptorSet writes[2]={};
        for(unsigned i=0;i<2;++i)
        {
            writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet=set;
            writes[i].dstBinding=i;
            writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].descriptorCount=1;
            writes[i].pBufferInfo=buffers+i;
        }
        vkUpdateDescriptorSets(d,2,writes,0,nullptr);
        VkPipelineLayoutCreateInfo bi={};
        bi.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        bi.setLayoutCount=1;
        bi.pSetLayouts=&layout;
        if(vkCreatePipelineLayout(d,&bi,nullptr,&binding)!=VK_SUCCESS) return false;
        static const PxU32 code[]={
#include "ReadContacts.inl"
        };
        VkShaderModuleCreateInfo mi={};
        mi.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        mi.codeSize=sizeof(code);
        mi.pCode=code;
        VkShaderModule module;
        if(vkCreateShaderModule(d,&mi,nullptr,&module)!=VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci={};
        ci.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module=module;
        ci.stage.pName="main";
        ci.layout=binding;
        const auto result=vkCreateComputePipelines(d,VK_NULL_HANDLE,1,&ci,nullptr,&pipeline);
        vkDestroyShaderModule(d,module,nullptr);
        return result==VK_SUCCESS;
    }
    void record(VkCommandBuffer cmd)
    {
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,binding,0,1,&set,0,nullptr);
        vkCmdDispatch(cmd,(active+63)/64,1,1);
    }
    ~Consumer()
    {
        if(pipeline) vkDestroyPipeline(device,pipeline,nullptr);
        if(binding) vkDestroyPipelineLayout(device,binding,nullptr);
        if(pool) vkDestroyDescriptorPool(device,pool,nullptr);
        if(layout) vkDestroyDescriptorSetLayout(device,layout,nullptr);
    }
};
struct Client
{
    static constexpr unsigned bytes=capacity*1024,base=32;
    sceneread::Allocation host,device;
    sceneread::Client sync;
    Consumer reader;
    bool init(DeviceContext& ctx)
    {
        const auto d=PxGetVulkanDevice(ctx);
        static_assert(active*96<=sizeof(sceneread::Results),"consumer output capacity");
        return sync.init(ctx) && device.init(d,bytes,false) && host.init(d,bytes,true) &&
               reader.init(sync.device,device.buffer,sync.host.buffer);
    }
    template<class T> void get(T& value,const void* src) { std::memcpy(&value,src,sizeof(T)); }

    bool read(DeviceContext& ctx,PxScene& scene,std::vector<PxGpuContactPair>& out,unsigned frame,bool mixed)
    {
        PxVulkanContactRead r;
        r.data=host.buffer;
        r.dataBytes=bytes;
        r.byteOffset=base;
        auto* dst=static_cast<PxU8*>(host.mapped)+base;
        auto& header=*reinterpret_cast<PxVulkanContactHeader*>(dst);
        auto clean=[&](unsigned start,unsigned end) {
            auto* data=static_cast<PxU8*>(host.mapped);
            for(unsigned i=start;i<end;++i) if(data[i]!=0xcd) return false;
            return true;
        };
        auto copy=[&]() { return PxCopyVulkanContactData(scene,ctx,r); };
        std::memset(host.mapped,0xcd,bytes);
        if(!frame)
        {
            r.byteOffset=4;
            if(copy() || !clean(0,bytes)) return false;
            r.byteOffset=base;
            if(scene.getFlags() & PxSceneFlag::eENABLE_DIRECT_GPU_API)
                return !copy() && clean(0,bytes);
            if(!copy() || header.pairCount || header.status || header.requiredBytes!=16 ||
               !clean(0,base) || !clean(base+16,bytes)) return false;
            return true;
        }
        r.maxPairs=active-1;
        if(copy() || header.status!=1 || header.pairCount!=active || !clean(base+16,bytes)) return false;
        const PxU32 required=header.requiredBytes;
        if(required>bytes-base || required<16+active*64) return false;
        r.maxPairs=active;
        r.dataBytes=base+required-1;
        if(copy() || header.status!=2 || header.requiredBytes!=required || !clean(base+16,bytes)) return false;
        r.dataBytes=base+required;
        if(!copy() || header.status || header.pairCount!=active || header.requiredBytes!=required ||
           !clean(0,base) || !clean(base+required,bytes)) return false;
        std::vector<PxU8> expected(dst,dst+required);
        if(mixed)
        {
            // Compare the projected CUDA subset, in order, with the
            // self-contained full result. Return to all pairs asynchronously.
            r.includeModified=false;
            if(!copy() || header.status || header.pairCount!=active-128 || header.requiredBytes>=required) return false;
            const auto* all=reinterpret_cast<const PxVulkanContactPair*>(expected.data()+16);
            const auto* filtered=reinterpret_cast<const PxVulkanContactPair*>(dst+16);
            unsigned id=0;
            for(unsigned i=0;i<active;i++)
            {
                const auto& a=all[i];
                if(a.pointStride==32) continue;
                if(id>=header.pairCount) return false;
                const auto& z=filtered[id++];
                const auto span=a.frictionPatches+52*a.nbPatches-a.contactPatches;
                if(std::memcmp(&a.transformCacheRef0,&z.transformCacheRef0,48) ||
                   a.contactPatches>required || span>required-a.contactPatches ||
                   z.contactPatches>header.requiredBytes || span>header.requiredBytes-z.contactPatches ||
                   std::memcmp(expected.data()+a.contactPatches,dst+z.contactPatches,span)) return false;
            }
            if(id!=header.pairCount) return false;
            r.includeModified=true;
        }

        // Transfer-fill a device-local buffer and consume after the signal.
        auto& producer=sync.cmds[0];
        auto& consumer=sync.cmds[1];
        if(vkResetCommandPool(sync.device,sync.pool,0)!=VK_SUCCESS) return false;
        VkCommandBufferBeginInfo begin={};
        begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if(vkBeginCommandBuffer(producer,&begin)!=VK_SUCCESS) return false;
        vkCmdFillBuffer(producer,device.buffer,0,bytes,0xcdcdcdcdu);
        if(vkEndCommandBuffer(producer)!=VK_SUCCESS || vkBeginCommandBuffer(consumer,&begin)!=VK_SUCCESS) return false;
        VkBufferCopy region={0,0,bytes};
        reader.record(consumer);
        vkCmdCopyBuffer(consumer,device.buffer,host.buffer,1,&region);
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(consumer,VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
        if(vkEndCommandBuffer(consumer)!=VK_SUCCESS) return false;
        VkSubmitInfo info={};
        info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount=1;
        info.pCommandBuffers=&producer;
        info.signalSemaphoreCount=1;
        info.pSignalSemaphores=&sync.producer;
        r.data=device.buffer;
        r.wait=sync.producer;
        r.signal=sync.consumer;
        if(PxSubmitVulkan(ctx,info)!=VK_SUCCESS || !copy()) return false;
        VkPipelineStageFlags stage=VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        info.signalSemaphoreCount=0;
        info.waitSemaphoreCount=1;
        info.pWaitSemaphores=&sync.consumer;
        info.pWaitDstStageMask=&stage;
        info.pCommandBuffers=&consumer;
        if(PxSubmitVulkan(ctx,info,sync.fence)!=VK_SUCCESS ||
           vkWaitForFences(sync.device,1,&sync.fence,VK_TRUE,10000000000ull)!=VK_SUCCESS ||
           vkResetFences(sync.device,1,&sync.fence)!=VK_SUCCESS || std::memcmp(expected.data(),dst,required) ||
           !clean(0,base) || !clean(base+required,bytes)) return false;
        const auto* src=reinterpret_cast<const PxVulkanContactPair*>(dst+16);
        const auto* sample=static_cast<const PxU32*>(sync.host.mapped);
        unsigned cursor=16+64*active;
        out.resize(active);
        for(auto& pair:out)
        {
            if(src->contactPatches!=cursor || src->contactPoints!=cursor+64*src->nbPatches ||
               src->contactForces!=src->contactPoints+src->pointStride*src->nbContacts ||
               (src->pointStride!=16 && src->pointStride!=32) || src->frictionPatches>=required ||
               cursor+64>required) return false;
            const auto& patch=*reinterpret_cast<const PxContactPatch*>(dst+cursor);
            const bool faces=(patch.internalFlags&PxContactPatch::eHAS_FACE_INDICES)!=0;
            const bool edit=(patch.internalFlags&PxContactPatch::eCOMPRESSED_MODIFIED_CONTACT)!=0;
            if(src->pointStride!=(edit ? 32u : 16u) ||
               src->frictionPatches!=src->contactForces+(faces ? 8 : 4)*src->nbContacts) return false;
            cursor=(src->frictionPatches+52*src->nbPatches+15)&~15u;
            if(cursor>required) return false;
            pair.contactPatches=dst+src->contactPatches;
            pair.contactPoints=dst+src->contactPoints;
            pair.contactForces=reinterpret_cast<float*>(dst+src->contactForces);
            pair.frictionPatches=dst+src->frictionPatches;
            pair.transformCacheRef0=src->transformCacheRef0;
            pair.transformCacheRef1=src->transformCacheRef1;
            pair.nodeIndex0=PxNodeIndex(src->nodeIndex0);
            pair.nodeIndex1=PxNodeIndex(src->nodeIndex1);
            pair.actor0=reinterpret_cast<PxActor*>(src->actor0);
            pair.actor1=reinterpret_cast<PxActor*>(src->actor1);
            pair.nbContacts=src->nbContacts;
            pair.nbPatches=src->nbPatches;
            if(!pair.nbContacts || pair.nbPatches!=1) return false;
            const unsigned j=pair.nbContacts-1;
            const auto* last=pair.contactPoints+j*src->pointStride;
            const auto& friction=*reinterpret_cast<const PxFrictionPatch*>(pair.frictionPatches);
            const auto n=friction.anchorCount;
            const PxVec3 zero(0);
            const PxU32 face=faces ? *reinterpret_cast<const PxU32*>(dst+src->contactForces+4*(pair.nbContacts+j)) : PX_MAX_U32;
            if(n>2 || std::memcmp(sample,&src->actor0,16) || std::memcmp(sample+4,&src->nodeIndex0,16) ||
               std::memcmp(sample+8,&patch.normal,12) || sample[11]!=patch.internalFlags ||
               std::memcmp(sample+12,last,12) || std::memcmp(sample+15,pair.contactForces+j,4) ||
               std::memcmp(sample+16,edit ? static_cast<const void*>(last+16) : &zero,12) || sample[19]!=face ||
               std::memcmp(sample+20,n ? friction.anchorImpulses+n-1 : &zero,12) || sample[23]!=n) return false;
            sample+=24;
            ++src;
        }
        return cursor==required;
    }
};
#endif

bool run(PxPhysics& physics,DeviceContext& ctx,FILE* trace,PxSolverType::Enum solver,bool mixed,bool directMode)
{
    Dispatcher dispatcher;
    Client client;
    Edit edit;
    if(!client.init(ctx)) return false;
    PxSceneDesc d(physics.getTolerancesScale());
    d.cpuDispatcher=&dispatcher;
    d.filterShader=mixed ? modification::filterPairs : notifyContacts;
    d.contactModifyCallback=&edit;
    d.solverType=solver;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.gravity=PxVec3(0,-8,0);
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING|PxSceneFlag::eENABLE_BODY_ACCELERATIONS;
    if(directMode) d.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
#ifdef TEST_CUDA
    d.cudaContextManager=&ctx;
    auto* scene=physics.createScene(d);
#else
    auto* scene=PxCreateVulkanScene(physics,d,ctx);
#endif
    if(!scene) return false;
    std::vector<PxGpuContactPair> pairs;
#ifndef TEST_CUDA
    if(!client.read(ctx,*scene,pairs,0,mixed)) return false;
#endif
    auto* mat=physics.createMaterial(0.5f,0.5f,0);
    auto* box=physics.createShape(PxBoxGeometry(0.5f,0.5f,0.5f),*mat);
    auto* sphere=physics.createShape(PxSphereGeometry(0.5f),*mat);
    auto* surface=triangleSurface(physics,*mat,1);
    auto* special=physics.createShape(PxSphereGeometry(0.5f),*mat);
    if(!surface) return false;
    sphere->setSimulationFilterData(PxFilterData(1,0,0,0));
    mat->release();
    PxRigidActor* bottom[capacity];
    PxRigidDynamic* top[capacity];
    for(unsigned i=0;i<capacity;++i)
    {
        unsigned kind=i/64;
        const PxVec3 pos(float(i%32)*8,0,float(i/32)*8);
        auto* a=top[i]=physics.createRigidDynamic(PxTransform(pos+(i>=active ? PxVec3(0.875f,0.875f,0) : PxVec3(0,1,0))));
        a->attachShape(kind==2 ? *box : kind==4 ? *special : *sphere);
        a->setLinearVelocity(PxVec3(0.125f,-0.125f,0));
        auto* b=bottom[i]=kind==3 ? static_cast<PxRigidActor*>(physics.createRigidDynamic(PxTransform(pos))) :
                                    static_cast<PxRigidActor*>(physics.createRigidStatic(PxTransform(pos)));
        b->attachShape(kind==1 ? *surface : kind>=3 ? *special : *box);
        scene->addActor(*a);
        scene->addActor(*b);
    }
    for(auto* s:{box,sphere,surface,special}) s->release();
    bool ok=true;
    unsigned contacts=0,anchors=0;
    for(unsigned f=1;f<=3 && ok;++f)
    {
        scene->simulate(1.f/64);
        if(!scene->fetchResults(true) || !client.read(ctx,*scene,pairs,f,mixed))
        { std::fprintf(stderr,"Contact snapshot submission failed frame %u\n",f); ok=false; break; }
        std::vector<Record> records(active);
        for(const auto& pair:pairs)
        {
            unsigned i=0;
            while(i<active && pair.actor0!=top[i] && pair.actor1!=top[i]) ++i;
            if(i>=active || records[i].seen || pair.nbPatches!=1 || !pair.nbContacts || pair.nbContacts>6 ||
               !pair.contactPatches || !pair.frictionPatches || !pair.contactForces || !pair.contactPoints)
            { std::fprintf(stderr,"Contact identity %u patches %u contacts %u\n",i,pair.nbPatches,pair.nbContacts); ok=false; break; }
            auto& v=records[i];
            v.seen=true;
            v.orientation=pair.actor0==top[i] ? 0 : 1;
            v.refs[0]=pair.transformCacheRef0;
            v.refs[1]=pair.transformCacheRef1;
            const auto other=i/64==3 ? static_cast<PxRigidDynamic*>(bottom[i])->getGPUIndex() : PX_INVALID_NODE;
            if((v.orientation ? pair.actor0 : pair.actor1)!=bottom[i] ||
               (v.orientation ? pair.nodeIndex1 : pair.nodeIndex0).getInd()!=PxNodeIndex(top[i]->getGPUIndex()).getInd() ||
               (v.orientation ? pair.nodeIndex0 : pair.nodeIndex1).getInd()!=PxNodeIndex(other).getInd())
            { std::fprintf(stderr,"Bad node %u: %u %u wanted %u %u\n",i,pair.nodeIndex0.index(),
                pair.nodeIndex1.index(),top[i]->getGPUIndex(),other); ok=false; break; }
            client.get(v.patch,pair.contactPatches);
            client.get(v.friction,pair.frictionPatches);
            auto& p=v.patch;
            const bool modified=(p.internalFlags&PxContactPatch::eCOMPRESSED_MODIFIED_CONTACT)!=0;
            const bool faces=(p.internalFlags&PxContactPatch::eHAS_FACE_INDICES)!=0;
            if(p.startContactIndex || p.nbContacts!=pair.nbContacts || v.friction.anchorCount>2 ||
               modified!=(mixed && (i/64==2 || i/64==4)) || faces!=(i/64==1))
            { std::fprintf(stderr,"Bad contact layout %u flags %x points %u/%u anchors %u\n",i,
                p.internalFlags,p.nbContacts,pair.nbContacts,v.friction.anchorCount); ok=false; break; }
            v.count=pair.nbContacts;
            contacts+=v.count;
            anchors+=v.friction.anchorCount;
            for(unsigned j=0;j<v.count;++j)
            {
                PxExtendedContact c;
                if(modified) client.get(c,pair.contactPoints+j*sizeof(PxExtendedContact));
                else client.get(static_cast<PxContact&>(c),pair.contactPoints+j*sizeof(PxContact));
                v.points[j]=c.contact;
                v.distance[j]=c.separation;
                client.get(v.force[j],pair.contactForces+j);
                v.faces[j]=PX_MAX_U32;
                if(faces) client.get(v.faces[j],pair.contactForces+v.count+j);
                v.target[j]=modified ? c.targetVelocity : PxVec3(0);
                v.limit[j]=modified ? c.maxImpulse : 0;
                if(modified && (v.target[j]!=PxVec3(0.125f,0,0) || v.limit[j]!=0.25f ||
                   !v.points[j].isFinite() || !PxIsFinite(v.distance[j]) ||
                   !PxIsFinite(v.force[j]) || v.force[j]<0 || v.force[j]>0.25f)) ok=false;
            }
        }
        for(unsigned i=0;i<active && ok;++i)
        {
            const auto& v=records[i];
            const auto& p=v.patch;
            if(mixed && (i/64==2 || i/64==4))
            {
#ifdef TEST_CUDA
                if(v.seen) ok=false;
#else
                if(!v.seen || !p.normal.isFinite() || !v.count) ok=false;
                for(unsigned k=0;k<v.friction.anchorCount;k++)
                    if(!v.friction.anchorPositions[k].isFinite() || !v.friction.anchorImpulses[k].isFinite()) ok=false;
#endif
                continue;
            }
            if(!v.seen) { std::fprintf(stderr,"Missing pair %u\n",i); ok=false; break; }
            std::fprintf(trace,"dc %u %u %u %u %u %u %u %u %u %u %u %u %u",unsigned(solver),unsigned(mixed),f,i,v.orientation,
                v.refs[0],v.refs[1],v.count,v.friction.anchorCount,p.internalFlags,p.materialFlags,p.materialIndex0,p.materialIndex1);
            auto vec=[&](PxVec3 x) { std::fprintf(trace," %.9g %.9g %.9g",x.x,x.y,x.z); };
            vec(p.normal);
            std::fprintf(trace," %.9g %.9g %.9g %.9g",p.dynamicFriction,p.staticFriction,p.restitution,p.damping);
            for(unsigned j=0;j<v.count;++j)
            {
                std::fprintf(trace," %u",v.faces[j]);
                vec(v.points[j]);
                std::fprintf(trace," %.9g %.9g",v.distance[j],v.force[j]);
                vec(v.target[j]);
                std::fprintf(trace," %.9g",v.limit[j]);
            }
            for(unsigned j=0;j<v.friction.anchorCount;++j)
            {
                vec(v.friction.anchorPositions[j]);
                vec(v.friction.anchorImpulses[j]);
            }
            std::fputc('\n',trace);
        }
    }
    for(auto* a:top) a->release();
    for(auto* b:bottom) b->release();
    scene->release();
    std::printf("Direct contacts %u: %u points %u anchors %u modified pairs\n",unsigned(solver),contacts,anchors,edit.calls);
    return ok && contacts>=3*(active-(mixed ? 128u : 0u)) && anchors && edit.calls==(mixed ? 3*128u : 0u);
}

#ifndef TEST_CUDA
bool stress(PxPhysics& physics,DeviceContext& ctx)
{
    // Cross the 128 x 128 prefix boundary with a nonuniform final group.
    constexpr unsigned count=128*128+1;
    constexpr unsigned bytes=16+208*count+624;
    sceneread::Allocation host;
    sceneread::Client sync;
    Dispatcher dispatcher;
    if(!host.init(PxGetVulkanDevice(ctx),bytes,true) || !sync.init(ctx)) return false;
    PxSceneDesc d(physics.getTolerancesScale());
    d.cpuDispatcher=&dispatcher;
    d.filterShader=PxDefaultSimulationFilterShader;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
    d.gravity=PxVec3(0,-8,0);
    auto* scene=PxCreateVulkanScene(physics,d,ctx);
    if(!scene) return false;
    auto* mat=physics.createMaterial(0.5f,0.5f,0);
    auto* sphere=physics.createShape(PxSphereGeometry(0.5f),*mat);
    auto* floor=physics.createShape(PxBoxGeometry(270,0.5f,270),*mat);
    auto* pocket=triangleSurface(physics,*mat,4);
    if(!pocket) return false;
    auto* flat=physics.createRigidStatic(PxTransform(0,-0.5f,0));
    auto* corner=physics.createRigidStatic(PxTransform(512,-0.5f,0));
    flat->attachShape(*floor);
    corner->attachShape(*pocket);
    scene->addActor(*flat);
    scene->addActor(*corner);
    std::vector<PxActor*> actors;
    for(unsigned i=0;i<=count;i++)
    {
        const PxVec3 pos=i==count ? PxVec3(512,0.5f,0) : PxVec3(2.f*float(i%128),0.5f,2.f*float(i/128));
        auto* a=physics.createRigidDynamic(PxTransform(pos));
        a->attachShape(*sphere);
        actors.push_back(a);
    }
    if(!scene->addActors(actors.data(),count+1)) return false;
    for(auto* s:{pocket,floor,sphere}) s->release();
    mat->release();
    auto step=[&]() {
        PxU32 errors=0;
        return scene->simulate(1.f/64) && scene->fetchResults(true,&errors) && !errors;
    };
    PxVulkanContactRead r;
    r.data=host.buffer;
    r.dataBytes=bytes;
    r.signal=sync.consumer;
    if(!step() || !PxCopyVulkanContactData(*scene,ctx,r)) return false;
    // Let the next collision pass overwrite its input streams before
    // consuming the previous snapshot. Actor identities remain alive.
    scene->removeActors(actors.data(),count+1);
    if(!step()) return false;
    VkSubmitInfo info={};
    info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
    VkPipelineStageFlags stage=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    info.waitSemaphoreCount=1;
    info.pWaitSemaphores=&sync.consumer;
    info.pWaitDstStageMask=&stage;
    if(PxSubmitVulkan(ctx,info,sync.fence)!=VK_SUCCESS ||
       vkWaitForFences(sync.device,1,&sync.fence,VK_TRUE,10000000000ull)!=VK_SUCCESS) return false;
    auto* header=static_cast<PxVulkanContactHeader*>(host.mapped);
    const auto* pairs=reinterpret_cast<const PxVulkanContactPair*>(header+1);
    const auto* data=static_cast<const PxU8*>(host.mapped);
    bool ok=!header->status && header->pairCount==count+1 && header->requiredBytes==bytes;
    std::printf("Contact scan: %u pairs, %u bytes, status %u\n",header->pairCount,header->requiredBytes,header->status);
    std::vector<PxU64> ids;
    unsigned cursor=16+64*(count+1);
    for(unsigned i=0;i<=count && ok;i++)
    {
        const auto& pair=pairs[i];
        const unsigned n=pair.actor1==PxU64(size_t(corner)) ? 4u : 1u;
        if(pair.nbPatches!=n || pair.nbContacts!=n || pair.contactPatches!=cursor ||
           pair.contactPoints!=cursor+64*n || pair.contactForces!=cursor+80*n ||
           pair.frictionPatches!=cursor+(n==4 ? 88 : 84)*n ||
           (n==1 && pair.actor1!=PxU64(size_t(flat)))) { ok=false; break; }
        cursor=(pair.frictionPatches+52*n+15)&~15u;
        if(cursor>bytes) { ok=false; break; }
        ids.push_back(pair.actor0);
        const auto* patches=reinterpret_cast<const PxContactPatch*>(data+pair.contactPatches);
        const auto* forces=reinterpret_cast<const float*>(data+pair.contactForces);
        unsigned faces=0;
        for(unsigned j=0;j<n;j++)
        {
            if(patches[j].startContactIndex!=j || patches[j].nbContacts!=1 ||
               !patches[j].normal.isFinite() || !PxIsFinite(forces[j]) || forces[j]<0) ok=false;
            if(n==4)
            {
                PxU32 face;
                std::memcpy(&face,forces+n+j,4);
                if(face>=4) ok=false;
                else faces|=1u<<face;
            }
            else if(forces[j]!=0.125f) ok=false;
        }
        if(n==4 && faces!=15) ok=false;
    }
    std::vector<PxU64> wanted;
    for(auto* a:actors) wanted.push_back(PxU64(size_t(a)));
    std::sort(wanted.begin(),wanted.end());
    std::sort(ids.begin(),ids.end());
    r.signal=VK_NULL_HANDLE;
    ok=ok && cursor==bytes && ids==wanted && PxCopyVulkanContactData(*scene,ctx,r) &&
       !header->status && !header->pairCount && header->requiredBytes==16;
    for(auto* a:actors) a->release();
    corner->release();
    flat->release();
    scene->release();
    return ok;
}
#endif
}
