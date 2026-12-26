// SPDX-License-Identifier: Apache-2.0
// Build.ps1 -Client DirectErrors. Run DirectErrors.exe pgs|tgs check|run [--device N].
// Exercise validation and atomic commit across workgroups in a Direct-only scene.
#include <PxPhysicsAPI.h>
#include "RegressionAllocation.h"
#include "RegressionDevice.h"
#include <atomic>
#include <limits>

using namespace physx;
namespace {
constexpr PxU32 count=257;
struct Payload
{
    PxVec3 linear[count],angular[count];
};
struct Packet
{
    Payload fields;
    PxU32 status;
};
static_assert(sizeof(Packet)==24*count+4,"Direct record packing");
struct Motion
{
    PxTransform pose[count];
    Payload velocities;
    PxU32 status;
};
static_assert(sizeof(Motion)==52*count+4,"Motion record packing");

struct Errors : PxDefaultErrorCallback
{
    std::atomic<bool> failed{false};
    void reportError(PxErrorCode::Enum code,const char* msg,const char* file,int line) override
    {
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        PxDefaultErrorCallback::reportError(code,msg,file,line);
    }
};

struct Test
{
    PxScene* scene=nullptr;
    PxMaterial* mat=nullptr;
    PxRigidDynamic* actors[count]={};
    PxU32 ids[count]={};
    RegressionAllocation indices,data;
    VkDevice device=VK_NULL_HANDLE;
    VkSemaphore signal=VK_NULL_HANDLE,done=VK_NULL_HANDLE;
    VkFence fence=VK_NULL_HANDLE;
    ~Test()
    {
        if(fence) vkDestroyFence(device,fence,nullptr);
        if(signal) vkDestroySemaphore(device,signal,nullptr);
        if(done) vkDestroySemaphore(device,done,nullptr);
        for(auto*& actor:actors) PX_RELEASE(actor);
        PX_RELEASE(mat);
        PX_RELEASE(scene);
    }
    bool add(PxPhysics& sdk,PxU32 i)
    {
        auto* actor=actors[i]=sdk.createRigidDynamic(PxTransform(PxVec3(float(i),0,0),PxQuat(.6f,PxVec3(0,1,0))));
        if(actor && (i&1)) actor->setCMassLocalPose(PxTransform(PxVec3(.03125f,-.0625f,.125f),PxQuat(.2f,PxVec3(1,0,0))));
        return actor && PxRigidActorExt::createExclusiveShape(*actor,PxSphereGeometry(.125f),*mat)
                     && scene->addActor(*actor);
    }
    bool step()
    {
        PxU32 err=0;
        if(!scene->simulate(1.f/64.f) || !scene->fetchResults(true,&err) || err) return false;
        for(PxU32 i=0;i<count;++i)
        {
            ids[i]=actors[i]->getGPUIndex();
            if(ids[i]==PX_MAX_U32) return false;
        }
        return true;
    }
    template<class R> R request(const Payload& p)
    {
        std::memcpy(indices.mapped,ids,sizeof(ids));
        Packet packet={p,PX_MAX_U32};
        std::memcpy(data.mapped,&packet,sizeof(packet));
        R r;
        r.count=count;
        r.indices=indices.buffer;
        r.indexBytes=sizeof(ids);
        r.data=data.buffer;
        r.dataBytes=sizeof(packet);
        r.offsets[1]=offsetof(Payload,linear);
        r.offsets[2]=offsetof(Payload,angular);
        r.statusOffset=offsetof(Packet,status);
        return r;
    }
    bool verify(const char* op,const Payload& p,PxU32 status)
    {
        Packet actual;
        std::memcpy(&actual,data.mapped,sizeof(actual));
        const bool identical=!std::memcmp(&actual.fields,&p,sizeof(p));
        std::printf("%s expected=%08x status=%08x payload_match=%u\n",op,status,actual.status,unsigned(identical));
        return status==actual.status && identical;
    }
    bool write(PxVulkanContext& ctx,const Payload& p,PxU32 expected,PxU32 mask=3)
    {
        auto r=request<PxVulkanRigidWrite>(p);
        if(!(mask&1)) r.offsets[1]=VK_WHOLE_SIZE;
        if(!(mask&2)) r.offsets[2]=VK_WHOLE_SIZE;
        r.signal=signal;
        if(vkResetFences(device,1,&fence)!=VK_SUCCESS || !PxSubmitVulkanRigidDynamicWrite(*scene,ctx,r)) return false;
        return drain(ctx,signal) && verify("write",p,expected);
    }
    bool drain(PxVulkanContext& ctx,VkSemaphore semaphore)
    {
        VkSubmitInfo submit={};
        submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        const VkPipelineStageFlags stage=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        submit.waitSemaphoreCount=1;
        submit.pWaitSemaphores=&semaphore;
        submit.pWaitDstStageMask=&stage;
        if(PxSubmitVulkan(ctx,submit,fence)!=VK_SUCCESS || vkWaitForFences(device,1,&fence,VK_TRUE,10000000000ull)!=VK_SUCCESS)
        {
            vkDeviceWaitIdle(device);
            return false;
        }
        return true;
    }
    bool motion(PxVulkanContext& ctx,const Payload& velocities)
    {
        // Blocking reference, then two queued requests before the first
        // host wait. Invalid last index must preserve every output byte.
        auto* idsOut=static_cast<PxU32*>(indices.mapped);
        std::memcpy(idsOut,ids,sizeof(ids));
        std::memcpy(idsOut+count,ids,sizeof(ids));
        idsOut[2*count-1]=PX_MAX_U32;
        std::memset(data.mapped,0x55,3*sizeof(Motion));
        if(vkResetFences(device,1,&fence)!=VK_SUCCESS) return false;
        for(PxU32 i=0;i<3;++i)
        {
            const VkDeviceSize base=i*sizeof(Motion);
            PxVulkanRigidRead r;
            r.count=count;
            r.indices=indices.buffer;
            r.indexBytes=2*sizeof(ids);
            r.indexOffset=i==2 ? sizeof(ids) : 0;
            r.data=data.buffer;
            r.dataBytes=3*sizeof(Motion);
            r.offsets[0]=base;
            r.offsets[1]=base+offsetof(Motion,velocities);
            r.offsets[2]=r.offsets[1]+offsetof(Payload,angular);
            r.statusOffset=base+offsetof(Motion,status);
            if(i==1) r.signal=signal;
            if(i==2) { r.wait=signal; r.signal=done; }
            if(!PxGetVulkanRigidDynamicData(*scene,ctx,r))
            {
                if(i==2) vkDeviceWaitIdle(device);
                return false;
            }
        }
        if(!drain(ctx,done)) return false;
        Motion out[3];
        std::memcpy(out,data.mapped,sizeof(out));
        const bool match=out[0].status==0 && !std::memcmp(&out[0].velocities,&velocities,sizeof(velocities))
                         && !std::memcmp(out,out+1,sizeof(Motion));
        Motion untouched;
        std::memset(&untouched,0x55,sizeof(untouched));
        untouched.status=1u<<24;
        const bool intact=!std::memcmp(out+2,&untouched,sizeof(Motion));
        std::printf("motion actors=%u async_match=%u invalid_intact=%u\n",count,unsigned(match),unsigned(intact));
        return match && intact;
    }
    bool read(PxVulkanContext& ctx,const Payload& expected,PxU32 status=0)
    {
        Payload fill;
        std::memset(&fill,0x55,sizeof(fill));
        auto r=request<PxVulkanRigidRead>(fill);
        return PxGetVulkanRigidDynamicData(*scene,ctx,r)==(status==0) && verify("read",status?fill:expected,status);
    }
    bool run(PxPhysics& sdk,PxVulkanContext& ctx,PxCpuDispatcher& cpu,bool tgs)
    {
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_DIRECT_GPU_API|PxSceneFlag::eDISABLE_SLEEPING;
        desc.broadPhaseType=PxBroadPhaseType::eGPU;
        desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
        desc.cpuDispatcher=&cpu;
        desc.filterShader=PxDefaultSimulationFilterShader;
        desc.gravity=PxVec3(0);
        scene=PxCreateVulkanScene(sdk,desc,ctx);
        mat=sdk.createMaterial(.2f,.1f,0);
        if(!scene || !mat) return false;
        const auto d=PxGetVulkanDevice(ctx);
        device=d.device;
        VkSemaphoreCreateInfo si={};
        si.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkFenceCreateInfo fi={};
        fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if(vkCreateSemaphore(device,&si,nullptr,&signal)!=VK_SUCCESS || vkCreateSemaphore(device,&si,nullptr,&done)!=VK_SUCCESS ||
           vkCreateFence(device,&fi,nullptr,&fence)!=VK_SUCCESS ||
           !indices.init(d,2*sizeof(ids),true) || !data.init(d,3*sizeof(Motion),true)) return false;
        Payload a,b;
        for(PxU32 i=0;i<count;++i)
        {
            if(!add(sdk,i)) return false;
            a.linear[i]=PxVec3(float(i)/512,.25f,-0.f);
            a.angular[i]=PxVec3(-.125f,0,float(i)/1024);
            b.linear[i]=a.linear[i]+PxVec3(.125f);
            b.angular[i]=a.angular[i]-PxVec3(.25f);
        }
        if(!step() || !write(ctx,a,0) || !read(ctx,a) || !motion(ctx,a)) return false;
        const PxU32 last=ids[count-1];
        ids[count-1]=ids[0];
        if(!write(ctx,b,1u<<25)) return false;
        ids[count-1]=last;
        if(!read(ctx,a)) return false;
        ids[count-1]=PX_MAX_U32;
        if(!write(ctx,b,1u<<24) || !read(ctx,a,1u<<24)) return false;
        ids[count-1]=last;
        if(!read(ctx,a)) return false;
        Payload bad=b;
        bad.linear[count-1].x=(std::numeric_limits<float>::quiet_NaN)();
        if(!write(ctx,bad,1u<<26) || !read(ctx,a)) return false;
        bad=b;
        bad.angular[count-1].y=(std::numeric_limits<float>::infinity)();
        if(!write(ctx,bad,1u<<26) || !read(ctx,a)) return false;
        Payload mixed=a;
        std::memcpy(mixed.linear,b.linear,sizeof(b.linear));
        if(!write(ctx,b,0,1) || !read(ctx,mixed) || !write(ctx,b,0,2) || !read(ctx,b) || !motion(ctx,b)) return false;
        // Force a hole, then insert without simulating. Neither the old
        // nor the new node may receive a queued write until seeded.
        PX_RELEASE(actors[count-1]);
        if(!write(ctx,a,1u<<24) || !read(ctx,b,1u<<24) || !add(sdk,count-1)) return false;
        ids[count-1]=actors[count-1]->getGPUIndex();
        if(ids[count-1]==PX_MAX_U32 || !write(ctx,a,1u<<24)) return false;
        return step() && write(ctx,a,0) && read(ctx,a) && motion(ctx,a);
    }
};
}

int main(int argc,char** argv)
{
    if(argc<3 || (std::strcmp(argv[1],"pgs") && std::strcmp(argv[1],"tgs")) ||
       (std::strcmp(argv[2],"check") && std::strcmp(argv[2],"run")) || !regressionDevice::parse(argc,argv,3)) return 2;
    regressionDevice::config.enableValidation=!std::strcmp(argv[2],"check");
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    const bool ok=ctx && cpu && sdk && Test().run(*sdk,*ctx,*cpu,!std::strcmp(argv[1],"tgs"));
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    foundation->release();
    if(!ok || errors.failed) return 1;
    std::puts("Direct transaction validation passed");
    return 0;
}
