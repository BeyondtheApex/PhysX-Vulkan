// SPDX-License-Identifier: Apache-2.0
// One executable uses the same pre-allocator public API on both DLLs.
// Five rows exercise one complete uint4 and the next partial distance word.
#include "ComputeAuditScene.h"

namespace {
using namespace computeAudit;
constexpr PxU32 count=World::count;
constexpr PxU32 frames=14;
enum Scenario : PxU32 { Steady,TimeStep,Velocity,QueuedVelocity,Offsets,Hybrid,Reinsert,Scenarios };
const char* const names[]={"steady","dt","velocity","queued","offsets","hybrid","reinsert"};
struct Sample
{
    PxTransform pose[count];
    PxVec3 linear[count],angular[count];
    PxU32 status;
};
struct WriteData
{
    PxVec3 velocity[count];
    PxU32 status;
};
static_assert(sizeof(Sample)==264 && sizeof(WriteData)==64,"trace layout");

struct Transfers
{
    RegressionAllocation ids,rows,input;
    VkDevice device=VK_NULL_HANDLE;
    VkSemaphore signal=VK_NULL_HANDLE;
    VkFence consumed=VK_NULL_HANDLE;
    bool waiting=false;
    void open(PxVulkanContext& context)
    {
        const auto d=PxGetVulkanDevice(context);
        device=d.device;
        require(ids.init(d,count*4,true) && rows.init(d,sizeof(Sample),true) &&
                input.init(d,sizeof(WriteData),true),"Direct buffers");
        VkSemaphoreCreateInfo sem{};
        sem.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkFenceCreateInfo done{};
        done.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        require(vkCreateSemaphore(device,&sem,nullptr,&signal)==VK_SUCCESS &&
                vkCreateFence(device,&done,nullptr,&consumed)==VK_SUCCESS,"Direct synchronization objects");
    }
    void select(const World& w)
    {
        auto* indices=static_cast<PxU32*>(ids.mapped);
        for(PxU32 i=0;i<count;++i)
        {
            indices[i]=w.actors[i]->getGPUIndex();
            require(indices[i]!=PX_MAX_U32,"actor has no published GPU index");
        }
    }
    void launch(World& w,bool queued)
    {
        select(w);
        WriteData speed;
        for(auto& v:speed.velocity) v=PxVec3(128.f,0.f,0.f);
        speed.status=PX_MAX_U32;
        std::memcpy(input.mapped,&speed,sizeof(speed));
        PxVulkanRigidWrite request;
        request.indices=ids.buffer;
        request.indexBytes=count*4;
        request.count=count;
        request.data=input.buffer;
        request.dataBytes=sizeof(WriteData);
        request.offsets[PxRigidDynamicGPUAPIWriteType::eLINEAR_VELOCITY]=offsetof(WriteData,velocity);
        request.statusOffset=offsetof(WriteData,status);
        if(queued)
        {
            request.signal=signal;
            require(PxSubmitVulkanRigidDynamicWrite(*w.scene,*w.host.ctx,request),"enqueue new velocities");
            const VkPipelineStageFlags stage=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            VkSubmitInfo consume{};
            consume.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
            consume.waitSemaphoreCount=1;
            consume.pWaitSemaphores=&signal;
            consume.pWaitDstStageMask=&stage;
            require(PxSubmitVulkan(*w.host.ctx,consume,consumed)==VK_SUCCESS,"consume write semaphore");
            waiting=true;
        }
        else require(PxSetVulkanRigidDynamicData(*w.scene,*w.host.ctx,request),"write new velocities");
    }
    void finishWrite()
    {
        if(waiting)
        {
            require(vkWaitForFences(device,1,&consumed,VK_TRUE,UINT64_MAX)==VK_SUCCESS,"retire write consumer");
            waiting=false;
        }
        const auto* data=static_cast<const WriteData*>(input.mapped);
        require(!data->status,"device rejected velocities");
    }
    Sample read(const World& w)
    {
        select(w);
        std::memset(rows.mapped,0xff,sizeof(Sample));
        PxVulkanRigidRead request;
        request.indices=ids.buffer;
        request.indexBytes=count*4;
        request.count=count;
        request.data=rows.buffer;
        request.dataBytes=sizeof(Sample);
        request.offsets[PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE]=offsetof(Sample,pose);
        request.offsets[PxRigidDynamicGPUAPIReadType::eLINEAR_VELOCITY]=offsetof(Sample,linear);
        request.offsets[PxRigidDynamicGPUAPIReadType::eANGULAR_VELOCITY]=offsetof(Sample,angular);
        request.statusOffset=offsetof(Sample,status);
        require(PxGetVulkanRigidDynamicData(*w.scene,*w.host.ctx,request),"blocking Direct read");
        Sample result;
        std::memcpy(&result,rows.mapped,sizeof(result));
        require(!result.status,"device rejected read");
        return result;
    }
    ~Transfers()
    {
        // This fixture owns the isolated device. Drain on error as well as success.
        if(device) vkDeviceWaitIdle(device);
        if(consumed) vkDestroyFence(device,consumed,nullptr);
        if(signal) vkDestroySemaphore(device,signal,nullptr);
    }
};

void run(Host& host,FILE* trace,bool tgs,Scenario scenario)
{
    Transfers transfer;
    transfer.open(*host.ctx);
    World world(host);
    const bool write=scenario==Velocity || scenario==QueuedVelocity;
    world.open(tgs,write?-1.f:-1.625f,write?0.f:(scenario==TimeStep?64.f:8.f));
    for(PxU32 frame=0;frame<frames;++frame)
    {
        float dt=1.f/64.f;
        if(scenario==TimeStep) dt=frame==5?1.f/32.f:1.f/512.f;
        if(write && frame==5) transfer.launch(world,scenario==QueuedVelocity);
        if(scenario==Offsets)
        {
            if(frame==5) for(auto* s:world.shapes) s->setContactOffset(.25f);
            if(frame==6) world.shapes[count-1]->setContactOffset(.03125f);
            if(frame==7) for(auto* s:world.shapes) s->setContactOffset(.02f);
        }
        if(scenario==Hybrid && (frame==5 || frame==6))
            world.actors[count-1]->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD,frame==5);
        if(scenario==Reinsert && frame==5)
        {
            auto*& old=world.actors[count-1];
            world.scene->removeActor(*old);
            PX_RELEASE(old);
            // Keep the same row count and bounds, but replace the owner and velocity.
            world.add(count-1,-1.f,128.f);
        }
        const auto before=PxGetVulkanComputeStatistics(*host.ctx);
        world.step(dt);
        const auto after=PxGetVulkanComputeStatistics(*host.ctx);
        if(write && frame==5) transfer.finishWrite();
        const auto sample=transfer.read(world);
        std::printf("solver=%s case=%s frame=%u dt=%.8g submits=%llu x0=%.9g x4=%.9g vx4=%.9g\n",
            tgs?"tgs":"pgs",names[scenario],frame,dt,after.submissions-before.submissions,
            sample.pose[0].p.x,sample.pose[count-1].p.x,sample.linear[count-1].x);
        for(PxU32 i=0;i<count;++i)
        {
            const float x=sample.pose[i].p.x;
            require(sample.pose[i].isValid() && sample.linear[i].isFinite() && sample.angular[i].isFinite(),
                    "invalid pose or velocity");
            require(x<0.f,"CCD body crossed the wall");
            if(frame==5 && (write || scenario==TimeStep || (scenario==Reinsert && i==count-1)))
                require(x>-.9f,"fast body failed to approach wall");
        }
        require(std::fwrite(&sample,sizeof(sample),1,trace)==1,"trace write");
    }
}
}

int main(int argc,char** argv) try
{
    if(!regressionDevice::parse(argc,argv,2)) return 1;
    regressionDevice::config.enableValidation=true;
    FILE* trace=nullptr;
    require(fopen_s(&trace,argv[1],"wbx")==0 && trace,"choose a fresh CCD trace path");
    Errors errors;
    try
    {
        Host host(errors);
        host.open();
        for(PxU32 tgs=0;tgs<2;++tgs)
            for(PxU32 scenario=0;scenario<Scenarios;++scenario)
                run(host,trace,tgs!=0,Scenario(scenario));
    }
    catch(...)
    {
        std::fclose(trace);
        throw;
    }
    require(std::fclose(trace)==0,"trace close");
    require(!errors.failed,"SDK error during release");
    std::printf("PASS CCD reuse samples=%u bytes=%zu\n",2*Scenarios*frames,2*Scenarios*frames*sizeof(Sample));
    return 0;
}
catch(const std::exception& e)
{
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 2;
}
