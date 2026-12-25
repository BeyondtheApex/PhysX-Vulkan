// SPDX-License-Identifier: Apache-2.0
// The callback must see this step's positions, including in a mixed FEM scene.
#include <PxPhysicsAPI.h>
#include <extensions/PxDeformableVolumeExt.h>
#include <PxVulkanDevice.h>
#include <PxVulkanDeformableSurface.h>
#include <PxVulkanDeformableVolume.h>
#include "RegressionAllocation.h"
#include "RegressionDevice.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <initializer_list>
using namespace physx;

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable:4505)
#endif
#include "VolumePartners.h"
#include "SurfacePinCases.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace {
struct Errors final : PxDefaultErrorCallback
{
    std::atomic<PxU32> rejected{0},other{0};
    void reportError(PxErrorCode::Enum code,const char* text,const char* file,int line) override
    {
        if(code==PxErrorCode::eINVALID_OPERATION && std::strstr(text,"CUDA post-solve events"))
        {
            ++rejected;
            return;
        }
        if(code!=PxErrorCode::eDEBUG_INFO) ++other;
        PxDefaultErrorCallback::reportError(code,text,file,line);
    }
};

struct Legacy final : PxPostSolveCallback
{
    bool called=false;
    void onPostSolve(CUevent) override { called=true; }
};

struct Copy final : PxVulkanPostSolveCallback
{
    VkDescriptorBufferInfo src{};
    RegressionAllocation dst;
    PxU32 calls=0;

    bool init(PxVulkanDevice d,PxU32 count)
    {
        return src.buffer && src.range==count*sizeof(PxVec4) && dst.init(d,src.range,true);
    }

    void onPostSolve(VkCommandBuffer cmd) override
    {
        ++calls;
        const VkBufferCopy region={src.offset,0,src.range};
        vkCmdCopyBuffer(cmd,src.buffer,dst.buffer,1,&region);
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
    }
};

struct World
{
    PxScene* scene=nullptr;
    PxDeformableSurface* cloth=nullptr;
    PxDeformableVolume* body=nullptr;
    PxDeformableVolumeMesh* mesh=nullptr;
    PxVec4 *p=nullptr,*v=nullptr,*c=nullptr,*r=nullptr;
    ~World()
    {
        PxFreeVulkanVolumeHostMirror(p,v,c,r);
        PX_RELEASE(cloth);
        PX_RELEASE(body);
        PX_RELEASE(mesh);
        PX_RELEASE(scene);
    }
};

bool run(PxPhysics& sdk,PxVulkanContext& ctx,PxCpuDispatcher& cpu,PxSolverType::Enum solver)
{
    Legacy legacy;
    Copy surface,volume;
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.gravity=PxVec3(0.f);
    desc.solverType=solver;
    desc.deformableSurfacePostSolveCallback=&legacy;
    if((w.scene=PxCreateVulkanScene(sdk,desc,ctx))!=nullptr) return false;
    desc.deformableSurfacePostSolveCallback=nullptr;
    desc.deformableVolumePostSolveCallback=&legacy;
    if((w.scene=PxCreateVulkanScene(sdk,desc,ctx))!=nullptr) return false;
    desc.deformableVolumePostSolveCallback=nullptr;
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    if(!w.scene) return false;
    auto& scene=*w.scene;
    PxVec4 state[9];
    w.cloth=PxCreateVulkanDeformableSurface(sdk,ctx);
    if(!w.cloth || !setupPinnedSurface(sdk,*w.cloth,scene,0,state,1)) return false;
    for(PxU32 i=3;i<6;++i) state[i].x=.5f;
    const PxVulkanSurfaceHostData clothData={state,state+3,state+6,3};
    if(!PxUploadVulkanSurfaceData(*w.cloth,clothData,PxDeformableSurfaceDataFlag::eALL)) return false;

    w.body=PxCreateVulkanDeformableVolume(sdk,ctx);
    if(!w.body || !attachPartner(sdk,scene,*w.body,0,0,w.mesh)) return false;
    using Ext=PxDeformableVolumeExt;
    Ext::allocateAndInitializeHostMirror(*w.body,nullptr,w.p,w.v,w.c,w.r);
    if(!w.p || !w.v || !w.c || !w.r) return false;
    Ext::transform(*w.body,PxTransform(PxVec3(8,2,0)),1.f,w.p,w.v,w.c,w.r);
    Ext::updateMass(*w.body,100.f,50.f,w.p);
    for(PxU32 i=0;i<4;++i) w.v[i]=PxVec4(-.5f,0,0,w.v[i].w);
    const PxVulkanVolumeHostData bodyData={w.p,w.v,w.c,w.r,4,4};
    if(!PxUploadVulkanVolumeData(*w.body,bodyData,PxDeformableVolumeDataFlag::eALL)) return false;

    const auto sf=PxDeformableSurfaceDataFlag::ePOSITION_INVMASS;
    const auto vf=PxDeformableVolumeDataFlag::ePOSITION_INVMASS;
    const auto device=PxGetVulkanDevice(ctx);
    if(!PxGetVulkanSurfaceBuffer(*w.cloth,sf,surface.src) || !surface.init(device,3) ||
       !PxGetVulkanVolumeBuffer(*w.body,vf,volume.src) || !volume.init(device,4) ||
       !PxSetVulkanSurfacePostSolveCallback(scene,&surface) ||
       !PxSetVulkanVolumePostSolveCallback(scene,&volume)) return false;

    scene.setDeformableSurfaceGpuPostSolveCallback(&legacy);
    scene.setDeformableVolumeGpuPostSolveCallback(&legacy);
    // Both, volume alone, surface alone, neither. Each live callback copies
    // into coherent memory without invoking any SDK method on the worker.
    for(PxU32 frame=0;frame<4;++frame)
    {
        if(frame==1 && !PxSetVulkanSurfacePostSolveCallback(scene,nullptr)) return false;
        if(frame==2 && (!PxSetVulkanSurfacePostSolveCallback(scene,&surface) ||
                        !PxSetVulkanVolumePostSolveCallback(scene,nullptr))) return false;
        if(frame==3 && !PxSetVulkanSurfacePostSolveCallback(scene,nullptr)) return false;
        const float x=state[0].x,y=w.c[0].x;
        PxU32 error=0;
        if(!scene.simulate(1.f/64.f)) return false;
        const bool changedSurface=!frame && PxSetVulkanSurfacePostSolveCallback(scene,nullptr);
        const bool changedVolume=!frame && PxSetVulkanVolumePostSolveCallback(scene,nullptr);
        if(!scene.fetchResults(true,&error) || error || changedSurface || changedVolume) return false;
        if(!PxDownloadVulkanSurfaceData(*w.cloth,clothData,sf) ||
           !PxDownloadVulkanVolumeData(*w.body,bodyData,vf)) return false;
        if(legacy.called || !(state[0].x>x && w.c[0].x<y) ||
           surface.calls!=(frame<2?1u:2u) || volume.calls!=(!frame?1u:2u) ||
           (frame%2==0 && std::memcmp(surface.dst.mapped,state,3*sizeof(PxVec4))) ||
           (frame<2 && std::memcmp(volume.dst.mapped,w.c,4*sizeof(PxVec4))))
        {
            std::printf("FEM post-solve mismatch frame %u surface %u volume %u\n",frame,surface.calls,volume.calls);
            return false;
        }
    }
    std::printf("FEM post-solve %s surface %u volume %u, 224 bytes identical\n",
                solver==PxSolverType::ePGS?"PGS":"TGS",surface.calls,volume.calls);
    return true;
}
}

int main(int argc,char** argv)
{
    if(!regressionDevice::parse(argc,argv,1)) return 1;
    PxDefaultAllocator allocator;
    Errors errors;
    auto* base=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!base) return 1;
    regressionDevice::config.enableValidation=true;
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*base,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    auto* ctx=PxCreateVulkanContext(*base,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    const bool ok=ctx && cpu && sdk && run(*sdk,*ctx,*cpu,PxSolverType::ePGS) &&
                                      run(*sdk,*ctx,*cpu,PxSolverType::eTGS);
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    base->release();
    if(errors.rejected!=8 || errors.other) return 1;
    if(ok) std::puts("FEM post-solve callbacks passed");
    return ok?0:1;
}
