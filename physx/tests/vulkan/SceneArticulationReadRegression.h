// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace sceneart {
using ArtField=PxArticulationGPUAPIReadType;
constexpr unsigned selected=131;
constexpr unsigned widths[]={1,1,1,1,1,1,7,3,3,7,3,3,3,3,6,8,4,4,8};
#ifndef TEST_CUDA
struct ArtClient : sceneread::Client
{
    bool write(DeviceContext& ctx,PxScene& scene,const sceneread::Results& result,unsigned n,unsigned type,unsigned status=0)
    {
        using namespace sceneread;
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
        PxVulkanArticulationWrite w;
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
        if(type<14) w.type=PxArticulationGPUAPIWriteType::Enum(type);
        w.dataOffset=16;
        bool success;
        if(type==14)
        {
            PxVulkanArticulationCompute c;
            c.indices=w.indices;
            c.indexBytes=w.indexBytes;
            c.indexOffset=w.indexOffset;
            c.data=w.data;
            c.dataBytes=w.dataBytes;
            c.count=w.count;
            c.wait=w.wait;
            c.signal=w.signal;
            c.statusOffset=w.statusOffset;
            c.completionStatus=&completion;
            success=PxComputeVulkanArticulationData(scene,ctx,c);
        }
        else success=PxSetVulkanArticulationData(scene,ctx,w);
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
                bool async,unsigned records,unsigned n=selected,bool invalid=false,unsigned compute=0)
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
        if(compute)
        {
            PxVulkanArticulationCompute c;
            c.type=PxArticulationGPUAPIComputeType::Enum(compute);
            c.indices=r.indices;
            c.indexOffset=r.indexOffset;
            c.indexBytes=r.indexBytes;
            c.count=r.count;
            c.data=r.data;
            c.dataOffset=r.dataOffset;
            c.dataBytes=r.dataBytes;
            c.wait=r.wait;
            c.signal=r.signal;
            c.statusOffset=r.statusOffset;
            PxU32 completion=PX_MAX_U32;
            c.completionStatus=&completion;
            if(PxComputeVulkanArticulationData(scene,ctx,c)==invalid ||
               completion!=(invalid?1u<<24:0u)) return false;
        }
        else if(PxGetVulkanArticulationData(scene,ctx,r)!=(async || !invalid)) return false;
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
    // PGS/TGS pairs: baseline, all writes with explicit/implicit kinematics,
    // forces and drives only, then both paths with spherical and slider DOFs.
    const bool multi=mode>=8;
    const unsigned maxDofs=multi?4:2;
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.gravity=PxVec3(.2f,-9.81f,.1f);
    desc.filterShader=filter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_BODY_ACCELERATIONS|PxSceneFlag::eDISABLE_SLEEPING;
    desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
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
    auto* material=physics.createMaterial(.4f,.3f,.1f);
    if(!material) return false;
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
            if(i==1+u)
            {
                auto* shape=physics.createShape(PxSphereGeometry(.125f),*material,true);
                if(!shape || !link->attachShape(*shape)) return false;
                shape->release();
            }
            if(!i) continue;
            auto* j=link->getInboundJoint();
            j->setParentPose(PxTransform(PxVec3(.5f,0,0)));
            j->setChildPose(PxTransform(PxVec3(-.5f,0,0)));
            if(multi && i==2)
            {
                j->setJointType(PxArticulationJointType::eSPHERICAL);
                for(auto axis:{Axis::eTWIST,Axis::eSWING1,Axis::eSWING2})
                    j->setMotion(axis,PxArticulationMotion::eFREE);
                continue;
            }
            const bool slider=multi && u==0;
            j->setJointType(slider?PxArticulationJointType::ePRISMATIC:PxArticulationJointType::eREVOLUTE);
            const auto axis=slider?Axis::eY:Axis::eSWING2;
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
        if(m.maxLinks!=3 || m.maxDofs!=maxDofs || m.maxFixedTendons!=1 || m.maxFixedTendonJoints!=2 ||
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
        if(frame==0 && mode>=2)
        {
            // First two indices select the larger tree followed by the smaller one.
            for(unsigned field:{0u,1u,2u,3u,4u,5u,6u,7u,8u,9u,10u,11u,12u,13u})
            {
                if((mode==6 || mode==7) && (field<2 || (field>=5 && field<8))) continue;
                auto* src=result.data+4;
                std::memset(src,0xff,32*sizeof(float));
                if(field<5)
                {
                    src[0]=field?.125f*field:.125f;
                    src[1]=field?-.0625f*field:-.0625f;
                    src[maxDofs]=field?.03125f*field:.03125f;
                    if(multi)
                    {
                        src[2]=field?.015625f*field:.25f;
                        src[3]=field?-.25f*field:.125f;
                    }
                }
                else if(field==5)
                {
                    const float poses[]={.5f,.5f,.5f,.5f,2.f,5.f,1.f,0,0,0,1.f,-2.f,1.f,-1.f};
                    std::memcpy(src,poses,sizeof(poses));
                }
                else if(field<8)
                {
                    for(unsigned j=0;j<6;++j) src[j]=j<3?0:.125f*float(j-2);
                }
                else if(field<=9)
                {
                    for(unsigned j=0;j<15;++j) src[j]=.03125f*float(int(j)-6);
                }
                else if(field==10)
                {
                    const float params[]={18.f,.875f,17.f,.03125f,-.5f,.5f,.125f,0};
                    std::memcpy(src,params,sizeof(params));
                }
                else if(field==11)
                {
                    const float params[]={2.f,.5f,0,0,-1.5f,-.5f,0,0};
                    std::memcpy(src,params,sizeof(params));
                    const unsigned axis=Axis::eSWING2;
                    std::memcpy(src+2,&axis,4);
                    std::memcpy(src+6,&axis,4);
                }
                else if(field==12)
                {
                    const float params[]={15.f,.75f,9.f,.015625f};
                    std::memcpy(src,params,sizeof(params));
                }
                else
                {
                    const float params[]={.125f,.0625f,0,0,1.f,PX_MAX_F32,-PX_MAX_F32,0,
                                          .25f,0,-.125f,1.75f,.875f,1.f,2.f,0};
                    std::memcpy(src,params,sizeof(params));
                }
#ifdef TEST_CUDA
                std::memcpy(pinned,src,32*4);
                C::copyHToD(context,output,reinterpret_cast<float*>(pinned),32);
                {
                    PxScopedCudaLock lock(context);
                    if(context.getCudaContext()->streamSynchronize(nullptr)!=0) return false;
                }
                if(!scene->getDirectGPUAPI().setArticulationData(output,indices,
                    PxArticulationGPUAPIWriteType::Enum(field),2)) return false;
#else
                if(!client.write(context,*scene,result,2,field)) return false;
#endif
            }
        }
        // Querying either COM frame must propagate pending kinematics. Leave
        // automatic-only cases untouched until the next simulation.
        if(frame || mode<2 || (mode>=6 && mode<10))
        {
            for(bool gravity:{false,true})
            {
                const unsigned span=(6+maxDofs)*(gravity?1:18);
                const auto op=gravity?PxArticulationGPUAPIComputeType::eGRAVITY_COMPENSATION:
                                      PxArticulationGPUAPIComputeType::eDENSE_JACOBIANS;
#ifdef TEST_CUDA
                if(!scene->getDirectGPUAPI().computeArticulationData(output,indices,op,2)) return false;
                C::copyDToH(context,result.data+4,output,2*span);
#else
                if(!client.gather(context,*scene,result,0,true,4*span,4,false,op)) return false;
                if(std::memcmp(result.data+4,result.data+4+2*span,2*span*4)) return false;
#endif
                for(unsigned i=0;i<2;++i)
                {
                    const unsigned u=(i+frame+1)%2;
                    const unsigned cols=u?maxDofs:7;
                    const unsigned entries=(gravity?1:12)*cols;
                    const float* values=result.data+4+span*i;
                    std::fprintf(trace,"%s %u %u %u %u",gravity?"artgrav":"artjac",mode,frame,u,cols);
                    for(unsigned k=0;k<entries;++k) std::fprintf(trace," %.9g",double(values[k]));
                    std::fprintf(trace,"\n");
#ifndef TEST_CUDA
                    for(unsigned k=entries;k<span;++k)
                        if(std::memcmp(values+k,&ArtClient::guard,4)) return false;
#endif
                }
            }
            {
                using Op=PxArticulationGPUAPIComputeType;
                const unsigned pitch=6+maxDofs;
                const unsigned forces=2*pitch*pitch,momenta=forces+2*pitch,bias=momenta+12*pitch,end=bias+12;
                float* values=result.data+4;
#ifdef TEST_CUDA
                if(!scene->getDirectGPUAPI().computeArticulationData(output,indices,Op::eMASS_MATRICES,2) ||
                   !scene->getDirectGPUAPI().computeArticulationData(output+forces,indices,Op::eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION,2) ||
                   !scene->getDirectGPUAPI().computeArticulationData(output,indices,Op::eCENTROIDAL_MOMENTUM_MATRICES,2)) return false;
                C::copyDToH(context,values,output,end);
#else
                sceneread::Allocation selectedIds,block;
                const auto dev=PxGetVulkanDevice(context);
                if(!selectedIds.init(dev,8,true) || !block.init(dev,4*(end+3),true)) return false;
                std::memcpy(selectedIds.mapped,result.nodes,8);
                auto* raw=static_cast<PxU32*>(block.mapped);
                std::memset(raw,0xcd,4*(end+3));
                PxVulkanArticulationCompute req;
                req.indices=selectedIds.buffer;
                req.indexBytes=8;
                req.count=2;
                req.data=block.buffer;
                req.dataBytes=4*(end+3);
                req.dataOffset=8;
                req.statusOffset=0;
                req.type=Op::eMASS_MATRICES;
                if(!PxComputeVulkanArticulationData(*scene,context,req) || raw[0]) return false;
                req.type=Op::eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION;
                req.dataOffset+=4*forces;
                if(!PxComputeVulkanArticulationData(*scene,context,req) || raw[0]) return false;
                std::memcpy(values,raw+2,4*momenta);
                req.type=Op::eCENTROIDAL_MOMENTUM_MATRICES;
                req.dataOffset=8;
                // Reject a zero total mass before writing either output block.
                const unsigned floating=frame%2?0:1;
                const unsigned totalMass=2+floating*pitch*pitch+2*7+2;
                const unsigned saved=raw[totalMass];
                raw[totalMass]=0;
                if(PxComputeVulkanArticulationData(*scene,context,req) || raw[0]!=(1u<<26)) return false;
                for(unsigned k=2+momenta;k<end+3;++k) if(raw[k]!=ArtClient::guard) return false;
                raw[totalMass]=saved;
                if(!PxComputeVulkanArticulationData(*scene,context,req) || raw[0] || raw[1]!=ArtClient::guard ||
                   raw[end+2]!=ArtClient::guard || std::memcmp(values,raw+2,4*momenta)) return false;
                std::memcpy(values+momenta,raw+2+momenta,4*(end-momenta));
#endif
                for(unsigned i=0;i<2;++i)
                {
                    const unsigned u=(i+frame+1)%2;
                    const unsigned cols=u?maxDofs:7;
                    const unsigned start[]={i*pitch*pitch,forces+i*pitch,momenta+i*6*pitch,bias+i*6};
                    const unsigned size[]={cols*cols,cols,u?0:6*cols,u?0u:6u};
#ifndef TEST_CUDA
                    const unsigned span[]={pitch*pitch,pitch,6*pitch,6};
#endif
                    for(unsigned part=0;part<4;++part)
                    {
                        const auto* v=values+start[part];
                        std::fprintf(trace,"artdyn %u %u %u %u %u",mode,frame,u,part,cols);
                        for(unsigned k=0;k<size[part];++k) std::fprintf(trace," %.9g",double(v[k]));
                        std::fprintf(trace,"\n");
#ifndef TEST_CUDA
                        for(unsigned k=size[part];k<span[part];++k)
                            if(std::memcmp(v+k,&ArtClient::guard,4)) return false;
#endif
                    }
                }
            }
            for(unsigned space=0;space<2;++space)
            {
                const auto op=space?PxArticulationGPUAPIComputeType::eARTICULATION_COMS_ROOT_FRAME:
                                    PxArticulationGPUAPIComputeType::eARTICULATION_COMS_WORLD_FRAME;
#ifdef TEST_CUDA
                // CUDA 5.9.1 accumulates directly in the destination. Reusing
                // a dirty block corrupts both the total mass and first moment.
                std::memset(pinned,0,6*4);
                C::copyHToD(context,output,reinterpret_cast<float*>(pinned),6);
                {
                    PxScopedCudaLock lock(context);
                    if(context.getCudaContext()->streamSynchronize(nullptr)!=0) return false;
                }
                if(!scene->getDirectGPUAPI().computeArticulationData(output,indices,op,2)) return false;
                C::copyDToH(context,result.data+4,output,6);
#else
                if(!client.gather(context,*scene,result,7,space!=0,selected,selected,false,op)) return false;
                for(unsigned i=2;i<selected;++i)
                    if(std::memcmp(result.data+4+3*i,result.data+4+3*(i%2),12)) return false;
#endif
                for(unsigned i=0;i<2;++i)
                {
                    const auto* v=result.data+4+3*i;
                    std::fprintf(trace,"artcom %u %u %u %u %.9g %.9g %.9g\n",mode,frame,space,
                                 (i+frame+1)%2,double(v[0]),double(v[1]),double(v[2]));
                }
            }
        }
        if(mode==2 || mode==3 || mode==8 || mode==9)
        {
#ifdef TEST_CUDA
            if(!scene->getDirectGPUAPI().computeArticulationData(nullptr,indices,
               PxArticulationGPUAPIComputeType::eUPDATE_KINEMATIC,2)) return false;
#else
            if(!client.write(context,*scene,result,2,14)) return false;
#endif
        }
#ifndef TEST_CUDA
        if((mode==2 || mode==3) && frame==0)
        {
            scene->flushQueryUpdates();
            PxRaycastBuffer hit;
            if(!scene->raycast(PxVec3(-1.f,1.015625f,-3.f),PxVec3(0,0,1),4.f,hit) ||
               !hit.hasBlock || std::abs(hit.block.distance-1.875f)>1.e-4f) return false;
        }
#endif
        for(unsigned t=0;t<19;++t)
        {
            const unsigned span=t<6?maxDofs:t<9?1:t<15?3:t%2?1:2;
#ifdef TEST_CUDA
            if(!scene->getDirectGPUAPI().getArticulationData(output,indices,ArtField::Enum(t),selected)) return false;
            C::copyDToH(context,result.data+4,output,span*selected*widths[t]);
#else
            if(!client.gather(context,*scene,result,t,((frame+t)&1)!=0,selected*span)) return false;
#endif
            for(unsigned i=0;i<selected;++i)
            {
                const unsigned u=(i+frame+1)%2;
                const unsigned n=t<6?(u?maxDofs:1):t<9?1:t<15?2+u:u*span;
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
    material->release();
    scene->release();
    return true;
}

#ifndef TEST_CUDA
static bool jacobianWide(PxPhysics& physics,DeviceContext& context)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.gravity=PxVec3(0,-2,0);
    desc.filterShader=filter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    auto* scene=PxCreateVulkanScene(physics,desc,context);
    auto* tree=physics.createArticulationReducedCoordinate();
    if(!scene || !tree) return false;
    tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,true);
    constexpr unsigned dofs=70,n=dofs+1,span=(6+dofs)*n*6;
    PxArticulationLink* links[n]={};
    for(unsigned i=0;i<n;++i)
    {
        const unsigned parent=i?(i-1)/2:0;
        auto* link=links[i]=tree->createLink(i?links[parent]:nullptr,PxTransform(PxVec3(float(i),0,0)));
        if(!link) return false;
        link->setMass(1);
        if(!i) continue;
        auto* j=link->getInboundJoint();
        j->setJointType(PxArticulationJointType::ePRISMATIC);
        j->setMotion(PxArticulationAxis::eY,PxArticulationMotion::eFREE);
        j->setParentPose(PxTransform(PxVec3(float(i-parent),0,0)));
    }
    if(!scene->addArticulation(*tree)) return false;
    sceneread::Allocation ids,out;
    const auto device=PxGetVulkanDevice(context);
    if(!ids.init(device,4,true) || !out.init(device,4*(span+3),true)) return false;
    *static_cast<PxU32*>(ids.mapped)=tree->getGPUIndex();
    auto* raw=static_cast<PxU32*>(out.mapped);
    std::memset(raw,0xcd,4*(span+3));
    PxVulkanArticulationCompute r;
    r.type=PxArticulationGPUAPIComputeType::eDENSE_JACOBIANS;
    r.count=1;
    r.indices=ids.buffer;
    r.indexBytes=4;
    r.data=out.buffer;
    r.dataOffset=8;
    r.statusOffset=0;
    r.dataBytes=4*(span+2)-1;
    if(PxComputeVulkanArticulationData(*scene,context,r)) return false;
    r.dataBytes=4*(span+3);
    if(!PxComputeVulkanArticulationData(*scene,context,r) || raw[0] || raw[1]!=ArtClient::guard) return false;
    // A prismatic Y column contributes exactly one to every descendant's
    // Y velocity. Siblings are independent, including across lane 63.
    const auto* matrix=static_cast<const float*>(out.mapped)+2;
    unsigned descendants[dofs]={};
    std::vector<unsigned> expectedMass(dofs*dofs,0);
    for(unsigned i=1;i<n;++i)
    {
        const unsigned row=links[i]->getLinkIndex()-1;
        if(row>=dofs) return false;
        bool ancestor[dofs]={};
        for(unsigned j=i;j;j=(j-1)/2)
        {
            const unsigned col=links[j]->getLinkIndex()-1;
            if(col>=dofs) return false;
            ancestor[col]=true;
            ++descendants[col];
        }
        for(unsigned a=0;a<dofs;++a) if(ancestor[a])
            for(unsigned b=0;b<dofs;++b) if(ancestor[b]) ++expectedMass[a*dofs+b];
        for(unsigned k=0;k<6;++k)
            for(unsigned col=0;col<dofs;++col)
                if(matrix[(row*6+k)*dofs+col]!=(k==1 && ancestor[col]?1.f:0.f)) return false;
    }
    for(unsigned i=2+6*dofs*dofs;i<span+3;++i) if(raw[i]!=ArtClient::guard) return false;
    std::memset(raw,0xcd,4*(span+3));
    r.type=PxArticulationGPUAPIComputeType::eGRAVITY_COMPENSATION;
    r.dataBytes=4*(dofs+6+2);
    if(!PxComputeVulkanArticulationData(*scene,context,r) || raw[0] || raw[1]!=ArtClient::guard) return false;
    for(unsigned i=0;i<dofs;++i) if(matrix[i]!=2.f*descendants[i]) return false;
    for(unsigned i=2+dofs;i<span+3;++i) if(raw[i]!=ArtClient::guard) return false;
    // With unit masses and parallel slides, each matrix element counts
    // the links for which both of the corresponding joints are ancestors.
    std::memset(raw,0xcd,4*(span+3));
    r.type=PxArticulationGPUAPIComputeType::eMASS_MATRICES;
    r.dataBytes=4*((dofs+6)*(dofs+6)+2);
    if(!PxComputeVulkanArticulationData(*scene,context,r) || raw[0] || raw[1]!=ArtClient::guard) return false;
    for(unsigned i=0;i<dofs*dofs;++i) if(matrix[i]!=float(expectedMass[i])) return false;
    for(unsigned i=2+dofs*dofs;i<span+3;++i) if(raw[i]!=ArtClient::guard) return false;
    tree->release();
    scene->release();
    return true;
}

static bool comLong(PxPhysics& physics,DeviceContext& context)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.gravity=PxVec3(0);
    desc.filterShader=filter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    auto* scene=PxCreateVulkanScene(physics,desc,context);
    auto* tree=physics.createArticulationReducedCoordinate();
    ArtClient client;
    if(!scene || !tree || !client.init(context)) return false;
    constexpr float origin=1048576.f;
    constexpr unsigned links=137;
    double total=0,moment=0;
    PxArticulationLink* parent=nullptr;
    for(unsigned i=0;i<links;++i)
    {
        auto* link=tree->createLink(parent,PxTransform(PxVec3(origin+float(i),0,0)));
        if(!link) return false;
        const float mass=float(1u<<(i%4));
        link->setMass(mass);
        link->setCMassLocalPose(PxTransform(PxVec3(.25f,0,0),PxQuat(.5f,.5f,.5f,.5f)));
        if(parent)
        {
            auto* joint=link->getInboundJoint();
            joint->setJointType(PxArticulationJointType::eFIX);
            joint->setParentPose(PxTransform(PxVec3(1,0,0)));
        }
        parent=link;
        total+=mass;
        moment+=mass*i;
    }
    if(!scene->addArticulation(*tree)) return false;
    sceneread::Results result={};
    for(auto& index:result.nodes) index=tree->getGPUIndex();
    for(unsigned frame=0;frame<2;++frame)
    {
        if(frame)
        {
            // The query itself consumes a pending pose change.
            std::memset(result.data+4,0,28);
            result.data[7]=1;
            result.data[8]=-origin;
            if(!client.write(context,*scene,result,1,5)) return false;
        }
        for(unsigned space:{1u,0u})
        {
            const PxVec3 expected=space?PxVec3(0,0,float(moment/total)):
                PxVec3(float((frame?-origin:origin)+.25+moment/total),0,0);
            if(!client.gather(context,*scene,result,7,true,selected,selected,false,5+space)) return false;
            for(unsigned i=0;i<selected;++i)
            {
                const float* v=result.data+4+3*i;
                if(v[0]!=expected.x || v[1]!=expected.y || v[2]!=expected.z)
                {
                    std::fprintf(stderr,"COM %u %u %.9g %.9g %.9g expected %.9g %.9g %.9g\n",frame,space,
                                 double(v[0]),double(v[1]),double(v[2]),double(expected.x),double(expected.y),double(expected.z));
                    return false;
                }
            }
        }
    }
    result.nodes[selected-1]=PX_MAX_U32;
    if(!client.gather(context,*scene,result,7,false,selected,selected,true,5)) return false;
    tree->release();
    scene->release();
    return true;
}
#endif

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
    // Duplicate IDs, stale IDs and invalid active records must reject the
    // entire write. Invalid padding in an unused record is ignored.
    result.nodes[0]=tree;
    result.nodes[1]=tree;
    result.data[4]=.75f;
    result.data[5]=.375f;
    if(!client.write(context,*scene,result,2,4,1u<<25) ||
       !client.write(context,*scene,result,2,14,1u<<25)) return false;
    result.nodes[1]=PX_MAX_U32;
    if(!client.write(context,*scene,result,2,4,1u<<24) ||
       !client.write(context,*scene,result,2,14,1u<<24)) return false;
    result.nodes[1]=id;
    std::memset(result.data+4,0xff,4);
    if(!client.write(context,*scene,result,2,4,1u<<26) ||
       !client.gather(context,*scene,result,5,false,2,2) || v[0]!=.25f) return false;
    std::memset(result.data+4,0,14*4);
    result.data[7]=1.f;
    result.data[8]=34.f;
    if(!client.write(context,*scene,result,2,5,1u<<26) ||
       !client.gather(context,*scene,result,6,false,2,2) || v[4]==34.f || v[11]!=7.f) return false;
    // Preserve the zero-DOF tree and distinct subarrays on a round trip.
    for(unsigned t:{16u,18u})
    {
        if(!client.gather(context,*scene,result,t,true,8,2)) return false;
        const unsigned stride=widths[t];
        const unsigned at=t==16?0:4;
        result.data[4+stride+at]=.875f;
        result.data[4+3*stride+at]=.625f;
        std::memset(result.data+4+4*stride,0xff,4*stride*sizeof(float));
        if(!client.write(context,*scene,result,2,t==16?11:13) ||
           !client.gather(context,*scene,result,t,false,8,2) ||
           v[stride+at]!=.875f || v[3*stride+at]!=.625f) return false;
    }
    result.nodes[0]=id;
    // An edited zero-DOF tree may move while an unselected tree retains
    // its own pending edits until the next simulation.
    result.nodes[1]=tree;
    std::memset(result.data+4,0,14*4);
    result.data[7]=result.data[14]=1.f;
    result.data[8]=12.f;
    result.data[15]=16.f;
    if(!client.write(context,*scene,result,2,5) ||
       !client.write(context,*scene,result,1,14) ||
       !client.gather(context,*scene,result,9,false,4,2) ||
       v[4]!=12.f || v[11]!=13.f || v[18]!=16.f || v[25]>10.f) return false;
    scene->simulate(1.f/120);
    if(!scene->fetchResults(true) || !client.gather(context,*scene,result,9,true,4,2) ||
       v[4]!=12.f || v[11]!=13.f || v[25]<15.f) return false;
    result.nodes[1]=id;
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
    if(!client.gather(context,*scene,result,6,false,2,2) || v[4]!=-11 || v[11]!=12 ||
       !client.gather(context,*scene,result,16,true,0,2)) return false;
    fresh->release();
    idle->release();
    scene->release();
    return true;
}
#endif
}
