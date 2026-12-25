// SPDX-License-Identifier: Apache-2.0
#include "ArticulationDirect.h"

namespace {
constexpr PxU32 width=144,output=8,pose=112,velocity=128;
struct Events final : DirectAPI<width>
{
    using DirectAPI<width>::DirectAPI;
#ifdef TEST_CUDA
    CUevent events[7]={};
    ~Events()
    {
        PxScopedCudaLock lock(ctx);
        for(auto e:events) if(e) ctx.getCudaContext()->eventDestroy(e);
    }
    bool create()
    {
        PxScopedCudaLock lock(ctx);
        for(auto& e:events) if(ctx.getCudaContext()->eventCreate(&e,0)) return false;
        return true;
    }
    bool issue(Block& p,Op::Enum op,bool explicitUpdate)
    {
        auto& gpu=scene.getDirectGPUAPI();
        C::copyHToD(ctx,buf,p.data,width);
        {
            PxScopedCudaLock lock(ctx);
            if(ctx.getCudaContext()->eventRecord(events[0],nullptr)) return false;
        }
        if(!gpu.setArticulationData(buf,ids,Write::eJOINT_POSITION,1,events[0],events[1]) ||
           !gpu.setArticulationData(buf+1,ids,Write::eJOINT_VELOCITY,1,events[1],events[2]) ||
           (explicitUpdate && !gpu.computeArticulationData(nullptr,ids,Op::eUPDATE_KINEMATIC,1,events[2],events[3])) ||
           !gpu.computeArticulationData(op==Op::eUPDATE_KINEMATIC?nullptr:buf+output,ids,op,1,
                                        events[explicitUpdate?3:2],events[4]) ||
           !gpu.getArticulationData(buf+pose,ids,Read::eLINK_GLOBAL_POSE,1,events[4],events[5]) ||
           !gpu.getArticulationData(buf+velocity,ids,Read::eLINK_LINEAR_VELOCITY,1,events[5],events[6])) return false;
        {
            PxScopedCudaLock lock(ctx);
            if(ctx.getCudaContext()->eventSynchronize(events[6])) return false;
        }
        C::copyDToH(ctx,p.data,buf,width);
        return sync();
    }
#else
    VkSemaphore events[6]={};
    bool pending=false;
    ~Events()
    {
        if(pending) vkDeviceWaitIdle(device);
        for(auto e:events) if(e) vkDestroySemaphore(device,e,nullptr);
    }
    bool create()
    {
        VkSemaphoreCreateInfo si={};
        si.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        for(auto& e:events) if(vkCreateSemaphore(device,&si,nullptr,&e)!=VK_SUCCESS) return false;
        return true;
    }
    bool issue(Block& p,Op::Enum op,bool explicitUpdate)
    {
        std::memcpy(buf.mapped,&p,sizeof(p));
        VkSemaphore previous=VK_NULL_HANDLE;
        auto set=[&](auto& r,auto type,PxU32 job,PxU32 offset)
        {
            r.type=type;
            r.count=1;
            r.indices=ids.buffer;
            r.indexBytes=4;
            r.data=buf.buffer;
            r.dataBytes=sizeof(p);
            r.dataOffset=4*offset;
            r.statusOffset=4*(2+job);
            static_cast<PxU32*>(buf.mapped)[2+job]=PX_MAX_U32;
            r.wait=previous;
            r.signal=previous=events[job];
        };
        PxVulkanArticulationWrite w;
        set(w,Write::eJOINT_POSITION,0,0);
        if(!PxSubmitVulkanArticulationWrite(scene,ctx,w)) return false;
        pending=true;
        set(w,Write::eJOINT_VELOCITY,1,1);
        if(!PxSubmitVulkanArticulationWrite(scene,ctx,w)) return false;
        PxVulkanArticulationCompute q;
        if(explicitUpdate)
        {
            set(q,Op::eUPDATE_KINEMATIC,2,output);
            if(!PxSubmitVulkanArticulationData(scene,ctx,q)) return false;
        }
        set(q,op,3,output);
        if(!PxSubmitVulkanArticulationUpdateAndCompute(scene,ctx,q)) return false;
        PxVulkanArticulationRead r;
        set(r,Read::eLINK_GLOBAL_POSE,4,pose);
        if(!PxGetVulkanArticulationData(scene,ctx,r)) return false;
        set(r,Read::eLINK_LINEAR_VELOCITY,5,velocity);
        if(!PxGetVulkanArticulationData(scene,ctx,r)) return false;
        VkSubmitInfo info={};
        info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        const VkPipelineStageFlags stage=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        info.pWaitSemaphores=&previous;
        info.pWaitDstStageMask=&stage;
        info.waitSemaphoreCount=1;
        if(PxSubmitVulkan(ctx,info,fence)!=VK_SUCCESS ||
           vkWaitForFences(device,1,&fence,VK_TRUE,10000000000ull)!=VK_SUCCESS ||
           vkResetFences(device,1,&fence)!=VK_SUCCESS) return false;
        pending=false;
        std::memcpy(&p,buf.mapped,sizeof(p));
        for(PxU32 i=2;i<8;++i) if(p.data[i]!=0) return false;
        return true;
    }
#endif
};

bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_DIRECT_GPU_API|PxSceneFlag::eDISABLE_SLEEPING;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.gravity=PxVec3(0,-2,0);
#ifdef TEST_CUDA
    desc.cudaContextManager=&gpu;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,gpu);
#endif
    w.tree=sdk.createArticulationReducedCoordinate();
    if(!w.scene || !w.tree) return false;
    w.tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,bool(mode&2));
    auto* root=w.tree->createLink(nullptr,PxTransform(PxIdentity));
    auto* tip=root?w.tree->createLink(root,PxTransform(1,0,0)):nullptr;
    if(!tip) return false;
    for(auto* body:{root,tip}) body->setMass(2);
    auto* joint=tip->getInboundJoint();
    joint->setJointType(PxArticulationJointType::ePRISMATIC);
    joint->setMotion(PxArticulationAxis::eY,PxArticulationMotion::eFREE);
    joint->setParentPose(PxTransform(1,0,0));
    if(!w.scene->addArticulation(*w.tree) || !w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true)) return false;
    Events api(*w.scene,gpu);
    if(!api.init(w.tree->getGPUIndex()) || !api.create()) return false;
    for(PxU32 j=0;j<8;++j)
    {
        Events::Block p={};
        const float q=.125f*(j+1),v=.25f*(j+1);
        p.data[0]=q;
        p.data[1]=v;
        // Use a finite synthetic mass matrix and bias for this standalone
        // centroidal operation. Its input and untouched padding are checked too.
        if(j==Op::eCENTROIDAL_MOMENTUM_MATRICES)
            for(PxU32 i=0;i<7;++i) { p.data[output+8*i]=4; p.data[output+49+i]=.5f*(i+1); }
        if(!api.issue(p,Op::Enum(j),bool(mode&4))) return false;
        if(std::abs(p.data[pose+12]-p.data[pose+5]-q)>1e-6f ||
           std::abs(p.data[velocity+4]-p.data[velocity+1]-v)>1e-6f) return false;
        PxVec4 values[width/4];
        std::memcpy(values,p.data,sizeof(values));
        for(PxU32 i=0;i<width/4;i+=16)
            if(!trace.compare(values+i,PxMin(16u,width/4-i),j,"event chain")) return false;
    }
    return true;
}
}

int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,4,5,6,7};
    return sceneTraceMain(argc,argv,"Articulation events",modes,run);
}
