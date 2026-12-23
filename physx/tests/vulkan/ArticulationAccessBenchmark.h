// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <chrono>

namespace sceneart {
// Blocking end-to-end calls, with scene creation, warmup and index
// generation outside the timed region. Columns are count, operation
// (0 pose, 1 Jacobian, 2 mass, 3 velocity bias, 4 gravity), P50/P95 us.
static bool benchmarkAccess(PxPhysics& physics,DeviceContext& context,FILE* trace)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.gravity=PxVec3(.1f,-9.81f,-.2f);
    desc.filterShader=filter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=PxSolverType::eTGS;
#ifdef TEST_CUDA
    desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene) return false;
    constexpr unsigned count=1024,links=8,maxWords=6*links*(6+links-1)*count;
    std::vector<PxArticulationReducedCoordinate*> objects(count);
    for(unsigned i=0;i<count;++i)
    {
        auto* art=objects[i]=physics.createArticulationReducedCoordinate();
        if(!art) return false;
        art->setArticulationFlag(PxArticulationFlag::eFIX_BASE,(i%2)!=0);
        PxArticulationLink* parent=nullptr;
        for(unsigned j=0;j<links;++j)
        {
            auto* link=art->createLink(parent,PxTransform(PxVec3(float(j),float(i),0)));
            if(!link) return false;
            if(parent)
            {
                auto* joint=link->getInboundJoint();
                joint->setJointType(PxArticulationJointType::eREVOLUTE);
                joint->setMotion(PxArticulationAxis::eSWING2,PxArticulationMotion::eFREE);
                joint->setParentPose(PxTransform(PxVec3(.5f,0,0)));
                joint->setChildPose(PxTransform(PxVec3(-.5f,0,0)));
                joint->setJointVelocity(PxArticulationAxis::eSWING2,.025f);
            }
            parent=link;
        }
        if(!scene->addArticulation(*art)) return false;
    }
    for(unsigned i=0;i<3;++i)
    {
        scene->simulate(1.f/120);
        if(!scene->fetchResults(true)) return false;
    }
#ifdef TEST_CUDA
    using C=Ext::PxCudaHelpersExt;
    auto* ids=C::allocDeviceBuffer<PxArticulationGPUIndex>(context,count);
    auto* output=C::allocDeviceBuffer<float>(context,maxWords);
    auto* pinned=C::allocPinnedHostBuffer<PxArticulationGPUIndex>(context,count);
    if(!ids || !output || !pinned) return false;
#else
    sceneread::Allocation ids,output;
    const auto device=PxGetVulkanDevice(context);
    if(!ids.init(device,count*4,true) || !output.init(device,maxWords*4,false)) return false;
    auto* pinned=static_cast<PxArticulationGPUIndex*>(ids.mapped);
#endif
    for(unsigned i=0;i<count;++i) pinned[i]=objects[(i*599)%count]->getGPUIndex();
#ifdef TEST_CUDA
    C::copyHToD(context,ids,pinned,count);
    {
        PxScopedCudaLock lock(context);
        if(context.getCudaContext()->streamSynchronize(nullptr)!=0) return false;
    }
#endif
    using Clock=std::chrono::steady_clock;
    for(unsigned n:{1u,64u,count})
    {
        for(unsigned op:{0u,1u,2u,3u,4u})
        {
            auto invoke=[&]()
            {
#ifdef TEST_CUDA
                if(!op) return scene->getDirectGPUAPI().getArticulationData(output,ids,ArtField::eLINK_GLOBAL_POSE,n);
                return scene->getDirectGPUAPI().computeArticulationData(output,ids,PxArticulationGPUAPIComputeType::Enum(op),n);
#else
                if(!op)
                {
                    PxVulkanArticulationRead r;
                    r.type=ArtField::eLINK_GLOBAL_POSE;
                    r.count=n;
                    r.indices=ids.buffer;
                    r.indexBytes=4*count;
                    r.data=output.buffer;
                    r.dataBytes=4*maxWords;
                    return PxGetVulkanArticulationData(*scene,context,r);
                }
                PxVulkanArticulationCompute c;
                c.type=PxArticulationGPUAPIComputeType::Enum(op);
                c.count=n;
                c.indices=ids.buffer;
                c.indexBytes=4*count;
                c.data=output.buffer;
                c.dataBytes=4*maxWords;
                return PxComputeVulkanArticulationData(*scene,context,c);
#endif
            };
            for(unsigned i=0;i<16;++i) if(!invoke()) return false;
            std::vector<double> times(101);
            for(auto& us:times)
            {
                const auto start=Clock::now();
                if(!invoke()) return false;
                us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            }
            std::sort(times.begin(),times.end());
            std::fprintf(trace,"%u %u %.3f %.3f\n",n,op,times[50],times[95]);
            std::fflush(trace);
        }
    }
#ifdef TEST_CUDA
    C::freeDeviceBuffer(context,ids);
    C::freeDeviceBuffer(context,output);
    C::freePinnedHostBuffer(context,pinned);
#endif
    for(auto* art:objects) art->release();
    scene->release();
    return true;
}
}
