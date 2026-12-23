// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace sceneart {
using ArtField=PxArticulationGPUAPIReadType;
constexpr unsigned selected=131;
constexpr unsigned widths[]={1,1,1,1,1,1,7,3,3,7,3,3,3,3,6,8,4,4,8};
#ifndef TEST_CUDA
struct ArtClient : sceneread::Client
{
    PxVulkanArticulationRead config(unsigned type,unsigned n=selected)
    {
        PxVulkanArticulationRead r;
        r.indices=request.indices;
        r.indexBytes=request.indexBytes;
        r.indexOffset=request.indexOffset;
        r.data=request.data;
        r.dataBytes=request.dataBytes;
        r.dataOffset=16;
        r.count=n;
        r.type=ArtField::Enum(type);
        r.statusOffset=4;
        return r;
    }
    bool gather(DeviceContext& ctx,PxScene& scene,sceneread::Results& result,unsigned type,
                bool async,unsigned records,unsigned n=selected,bool invalid=false)
    {
        std::memcpy(host.mapped,result.nodes,sizeof(result.nodes));
        VkSubmitInfo info={};
        info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount=1;
        info.pCommandBuffers=cmds;
        info.signalSemaphoreCount=1;
        info.pSignalSemaphores=&producer;
        if(PxSubmitVulkan(ctx,info)!=VK_SUCCESS) return false;
        auto r=config(type,n);
        r.wait=producer;
        r.signal=async?consumer:VK_NULL_HANDLE;
        if(PxGetVulkanArticulationData(scene,ctx,r)!=(async || !invalid)) return false;
        info.signalSemaphoreCount=0;
        info.pCommandBuffers=cmds+1;
        info.waitSemaphoreCount=async?1u:0u;
        info.pWaitSemaphores=&consumer;
        VkPipelineStageFlags stage=VK_PIPELINE_STAGE_TRANSFER_BIT;
        info.pWaitDstStageMask=&stage;
        if(PxSubmitVulkan(ctx,info,fence)!=VK_SUCCESS ||
           vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX)!=VK_SUCCESS ||
           vkResetFences(device,1,&fence)!=VK_SUCCESS) return false;
        const auto* raw=static_cast<unsigned*>(host.mapped)+sceneread::count;
        if(raw[1]!=(invalid?1u<<24:0u)) return false;
        for(unsigned i=0;i<sceneread::size;++i)
            if(i!=1 && (invalid || i<4 || i>=4+records*widths[type]) && raw[i]!=guard) return false;
        std::memcpy(result.data,raw,sizeof(result.data));
        return true;
    }
};
#endif

static bool artReads(PxPhysics& physics,DeviceContext& context,FILE* trace,unsigned mode)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.gravity=PxVec3(.2f,-9.81f,.1f);
    desc.filterShader=filter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_BODY_ACCELERATIONS|PxSceneFlag::eDISABLE_SLEEPING;
    desc.solverType=mode?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(physics,desc,context);
    ArtClient client;
    if(!client.init(context)) return false;
#endif
    if(!scene) return false;
    using Axis=PxArticulationAxis;
    PxArticulationReducedCoordinate* trees[2]={};
    for(unsigned u=0;u<2;++u)
    {
        auto* art=trees[u]=physics.createArticulationReducedCoordinate();
        if(!art) return false;
        art->setSolverIterationCounts(4,2);
        art->setArticulationFlag(PxArticulationFlag::eFIX_BASE,u!=0);
        PxArticulationLink* links[3]={};
        for(unsigned i=0;i<2+u;++i)
        {
            auto* link=links[i]=art->createLink(i?links[i-1]:nullptr,PxTransform(PxVec3(float(i),float(2+u),0)));
            if(!link) return false;
            link->setMass(1.f+float(i)*.25f);
            link->setMassSpaceInertiaTensor(PxVec3(.4f,.6f,.7f));
            link->setCMassLocalPose(PxTransform(PxVec3(.125f,0,0),PxQuat(.5f,.5f,.5f,.5f)));
            if(!i) continue;
            auto* j=link->getInboundJoint();
            j->setParentPose(PxTransform(PxVec3(.5f,0,0)));
            j->setChildPose(PxTransform(PxVec3(-.5f,0,0)));
            j->setJointType(PxArticulationJointType::eREVOLUTE);
            const auto axis=Axis::eSWING2;
            j->setMotion(axis,PxArticulationMotion::eFREE);
            j->setJointVelocity(axis,.2f*i);
            j->setDriveParams(axis,PxArticulationDrive(20.f,2.f,12.f));
            j->setDriveTarget(axis,.1f*i);
            j->setDriveVelocity(axis,-.3f*i);
        }
        if(u)
        {
            auto* f=art->createFixedTendon();
            auto* s=art->createSpatialTendon();
            if(!f || !s) return false;
            f->setStiffness(26.f);
            f->setDamping(1.375f);
            f->setLimitStiffness(32.f);
            f->setRestLength(.0078125f);
            f->setOffset(-.03125f);
            f->setLimitParameters({-.015625f,.015625f});
            auto* root=f->createTendonJoint(nullptr,Axis::eSWING2,42.f,1.f/42.f,links[0]);
            if(!root || !f->createTendonJoint(root,Axis::eSWING2,1.25f,.8f,links[1])) return false;
            s->setStiffness(25.f);
            s->setLimitStiffness(12.f);
            s->setDamping(1.25f);
            s->setOffset(.03125f);
            auto* anchor=s->createAttachment(nullptr,.75f,PxVec3(.25f,.125f,0),links[0]);
            if(!anchor) return false;
            auto* end=s->createAttachment(anchor,1.125f,PxVec3(.125f,-.125f,0),links[2]);
            if(!end) return false;
            end->setRestLength(1.875f);
            end->setLimitParameters({1.5f,1.75f});
        }
        scene->addArticulation(*art);
    }
    sceneread::Results result={};
#ifdef TEST_CUDA
    using C=Ext::PxCudaHelpersExt;
    auto* indices=C::allocDeviceBuffer<PxArticulationGPUIndex>(context,selected);
    auto* pinned=C::allocPinnedHostBuffer<PxArticulationGPUIndex>(context,selected);
    auto* output=C::allocDeviceBuffer<float>(context,sceneread::size);
    if(!indices || !output || !pinned) return false;
#endif
    for(unsigned frame=0;frame<3;++frame)
    {
        scene->simulate(1.f/120);
        if(!scene->fetchResults(true)) return false;
        PxArticulationGPUAPIMaxCounts m;
#ifdef TEST_CUDA
        m=scene->getDirectGPUAPI().getArticulationGPUAPIMaxCounts();
#else
        if(!PxGetVulkanArticulationGPUAPIMaxCounts(*scene,m)) return false;
#endif
        if(m.maxLinks!=3 || m.maxDofs!=2 || m.maxFixedTendons!=1 || m.maxFixedTendonJoints!=2 ||
           m.maxSpatialTendons!=1 || m.maxSpatialTendonAttachments!=2) return false;
        for(unsigned i=0;i<selected;++i) result.nodes[i]=trees[(i+frame+1)%2]->getGPUIndex();
#ifdef TEST_CUDA
        std::memcpy(pinned,result.nodes,4*selected);
        C::copyHToD(context,indices,pinned,selected);
        {
            PxScopedCudaLock lock(context);
            if(context.getCudaContext()->streamSynchronize(nullptr)!=0) return false;
        }
#endif
        for(unsigned t=0;t<19;++t)
        {
            const unsigned span=t<6?2:t<9?1:t<15?3:t%2?1:2;
#ifdef TEST_CUDA
            if(!scene->getDirectGPUAPI().getArticulationData(output,indices,ArtField::Enum(t),selected)) return false;
            C::copyDToH(context,result.data+4,output,span*selected*widths[t]);
#else
            if(!client.gather(context,*scene,result,t,((frame+t)&1)!=0,selected*span)) return false;
#endif
            for(unsigned i=0;i<selected;++i)
            {
                const unsigned u=(i+frame+1)%2;
                const unsigned n=t<6?1+u:t<9?1:t<15?2+u:u*span;
                for(unsigned j=0;j<span;++j)
                {
                    const auto* v=result.data+4+(i*span+j)*widths[t];
                    if(j>=n)
                    {
#ifndef TEST_CUDA
                        for(unsigned k=0;k<widths[t];++k)
                            if(std::memcmp(v+k,&ArtClient::guard,4)) return false;
#endif
                        continue;
                    }
                    if(i>1)
                    {
                        const auto* first=result.data+4+((i%2)*span+j)*widths[t];
                        if(std::memcmp(first,v,4*(widths[t]-unsigned(t==15 || t==16 || t==18)))) return false;
                        continue;
                    }
                    std::fprintf(trace,"artread %u %u %u %u %u",mode,frame,t,u,j);
                    for(unsigned k=0;k<widths[t]-unsigned(t==15 || t==16 || t==18);++k)
                    {
                        if(t==16 && k==2)
                        {
                            unsigned axis;
                            std::memcpy(&axis,v+k,4);
                            std::fprintf(trace," %u",axis);
                        }
                        else std::fprintf(trace," %.9g",double(v[k]));
                    }
                    std::fprintf(trace,"\n");
                }
            }
        }
    }
#ifdef TEST_CUDA
    C::freeDeviceBuffer(context,indices);
    C::freeDeviceBuffer(context,output);
    C::freePinnedHostBuffer(context,pinned);
#endif
    for(auto* art:trees) art->release();
    scene->release();
    return true;
}

#ifndef TEST_CUDA
static bool artReadEdges(PxPhysics& physics,DeviceContext& context)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.gravity=PxVec3(0);
    desc.filterShader=filter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    auto* scene=PxCreateVulkanScene(physics,desc,context);
    ArtClient client;
    if(!scene || !client.init(context)) return false;
    sceneread::Results result={};
    auto makeFixed=[&](float x)
    {
        auto* art=physics.createArticulationReducedCoordinate();
        if(!art) return art;
        auto* root=art->createLink(nullptr,PxTransform(PxVec3(x,0,0)));
        auto* tip=art->createLink(root,PxTransform(PxVec3(x+1,0,0)));
        if(!root || !tip) return static_cast<PxArticulationReducedCoordinate*>(nullptr);
        tip->getInboundJoint()->setJointType(PxArticulationJointType::eFIX);
        tip->getInboundJoint()->setParentPose(PxTransform(PxVec3(1,0,0)));
        return scene->addArticulation(*art)?art:nullptr;
    };
    auto* idle=makeFixed(7);
    if(!idle) return false;
    const auto id=idle->getGPUIndex();
    for(auto& index:result.nodes) index=id;
    if(!client.gather(context,*scene,result,0,false,0) ||
       !client.gather(context,*scene,result,16,true,0)) return false;
    auto* art=physics.createArticulationReducedCoordinate();
    if(!art) return false;
    auto* root=art->createLink(nullptr,PxTransform(PxIdentity));
    auto* tip=art->createLink(root,PxTransform(PxVec3(1,0,0)));
    if(!root || !tip) return false;
    auto* joint=tip->getInboundJoint();
    joint->setJointType(PxArticulationJointType::eREVOLUTE);
    joint->setParentPose(PxTransform(PxVec3(1,0,0)));
    const auto axis=PxArticulationAxis::eSWING2;
    joint->setMotion(axis,PxArticulationMotion::eFREE);
    // Each child array must have its own destination even for an identical topology.
    PxArticulationFixedTendon* fixed[2];
    PxArticulationSpatialTendon* spatial[2];
    for(unsigned i=0;i<2;++i)
    {
        auto* f=fixed[i]=art->createFixedTendon();
        auto* s=spatial[i]=art->createSpatialTendon();
        if(!f || !s) return false;
        f->setStiffness(1.f+i);
        auto* start=f->createTendonJoint(nullptr,axis,1,1,root);
        if(!start || !f->createTendonJoint(start,axis,2.f+i,.5f,tip)) return false;
        auto* anchor=s->createAttachment(nullptr,1,PxVec3(0),root);
        if(!anchor) return false;
        auto* end=s->createAttachment(anchor,3.f+i,PxVec3(0),tip);
        if(!end) return false;
        end->setRestLength(3.f+i);
        s->setStiffness(5.f+i);
    }
    if(!scene->addArticulation(*art)) return false;
    PxArticulationGPUAPIMaxCounts m;
    if(!PxGetVulkanArticulationGPUAPIMaxCounts(*scene,m) || m.maxDofs!=1 || m.maxLinks!=2 ||
       m.maxFixedTendons!=2 || m.maxSpatialTendons!=2 || m.maxFixedTendonJoints!=2 ||
       m.maxSpatialTendonAttachments!=2) return false;
    const auto tree=art->getGPUIndex();
    if(tree==id) return false;
    auto r=client.config(18);
    auto accept=[&](const PxVulkanArticulationRead& read){return PxGetVulkanArticulationData(*scene,context,read);};
    r.dataBytes=16+4*32*selected-1;
    if(accept(r)) return false;
    r=client.config(18); r.statusOffset=16;
    if(accept(r)) return false;
    r=client.config(6); r.signal=client.consumer; r.statusOffset=VK_WHOLE_SIZE;
    if(accept(r)) return false;
    r=client.config(6); r.indexOffset=VK_WHOLE_SIZE-3;
    if(accept(r)) return false;
    r=client.config(6); r.dataOffset=VK_WHOLE_SIZE-3;
    if(accept(r)) return false;
    r=client.config(6); r.count=PX_MAX_U32;
    if(accept(r)) return false;
    r=client.config(19);
    if(accept(r)) return false;
    result.nodes[0]=tree;
    const float* v=result.data+4;
    for(unsigned frame=0;frame<4;++frame)
    {
        if(frame==2)
        {
            idle->putToSleep();
            fixed[1]->setStiffness(8.f);
            spatial[1]->setStiffness(9.f);
            joint->setDriveTarget(axis,.25f);
        }
        if(frame==1 || frame==3)
        {
            scene->simulate(1.f/60);
            if(!scene->fetchResults(true) || (frame==3 && !idle->isSleeping())) return false;
        }
        if(!client.gather(context,*scene,result,15,true,2,1) || v[0]!=1 || v[8]!=(frame<2?2.f:8.f) ||
           !client.gather(context,*scene,result,16,false,4,1) || v[4]!=2 || v[12]!=3 ||
           !client.gather(context,*scene,result,17,false,2,1) || v[0]!=5 || v[4]!=(frame<2?6.f:9.f) ||
           !client.gather(context,*scene,result,18,true,4,1) || v[12]!=3 || v[28]!=4 ||
           !client.gather(context,*scene,result,5,false,2,2) || v[0]!=(frame<2?0.f:.25f) ||
           !client.gather(context,*scene,result,9,true,4,2) || v[18]!=7 || v[25]!=8) return false;
        if(!frame)
        {
            for(unsigned t:{2u,12u,13u,14u})
            {
                const unsigned n=t==2?1:2;
                if(!client.gather(context,*scene,result,t,true,n,1)) return false;
                for(unsigned i=0;i<n*widths[t];++i) if(v[i]!=0) return false;
            }
        }
    }
    result.nodes[0]=id;
    result.nodes[selected-1]=tree;
    art->release();
    for(bool async:{false,true})
        if(!client.gather(context,*scene,result,9,async,selected*2,selected,true)) return false;
    result.nodes[selected-1]=PX_MAX_U32;
    if(!client.gather(context,*scene,result,6,true,selected,selected,true)) return false;
    auto* fresh=makeFixed(-11);
    if(!fresh || fresh->getGPUIndex()!=tree || !PxGetVulkanArticulationGPUAPIMaxCounts(*scene,m) ||
       m.maxFixedTendons!=2 || m.maxDofs!=1) return false;
    result.nodes[0]=tree;
    if(!client.gather(context,*scene,result,6,false,2,2) || v[4]!=-11 || v[11]!=7 ||
       !client.gather(context,*scene,result,16,true,0,2)) return false;
    fresh->release();
    idle->release();
    scene->release();
    return true;
}
#endif
}
