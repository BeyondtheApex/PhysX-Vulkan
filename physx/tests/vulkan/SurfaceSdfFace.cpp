// SPDX-License-Identifier: Apache-2.0
// Independent physical control for a surface on the planar face of a box.
// Compile with -DPX_SUPPORT_VULKAN_PHYSX=1 or -DPROBE_CUDA.
#include "PxPhysicsAPI.h"
#include "SDFCook.h"

#include <cstdio>
#include <cmath>
#ifdef PROBE_CUDA
#include "gpu/PxGpu.h"
#include "cudamanager/PxCudaContext.h"
struct Hook : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
using Context = physx::PxCudaContextManager;
#else
#include "PxVulkanContext.h"
#include "PxVulkanDeformableSurface.h"
using Context = physx::PxVulkanContext;
#endif

using namespace physx;
#include "SurfacePinCases.h"
struct World
{
    PxScene* scene;
    PxDeformableSurface* actor;
    PxRigidStatic* rigid=nullptr;
    ~World() { PX_RELEASE(actor); PX_RELEASE(rigid); PX_RELEASE(scene); }
};

static bool run(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,PxU32 mode,PxVec3 scale,float separation,float& error)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    setupPinnedSurfaceScene(desc,mode,42);
    desc.gravity=PxVec3(0.f);
#ifdef PROBE_CUDA
    desc.cudaContextManager=&context;
    World w{sdk.createScene(desc),sdk.createDeformableSurface(context)};
#else
    World w{PxCreateVulkanScene(sdk,desc,context),PxCreateVulkanDeformableSurface(sdk,context)};
#endif
    PxVec4 state[9];
    if(!w.scene || !w.actor || !setupPinnedSurface(sdk,*w.actor,*w.scene,mode,state,42)) return false;
    auto transfer=[&](bool upload){
#ifdef PROBE_CUDA
        context.acquireContext();
        auto* ctx=context.getCudaContext();
        PxVec4* fields[]={w.actor->getPositionInvMassBufferD(),w.actor->getVelocityBufferD(),w.actor->getRestPositionBufferD()};
        bool ok=true;
        for(PxU32 i=0;i<3;++i)
        {
            auto device=reinterpret_cast<CUdeviceptr>(fields[i]);
            auto* host=state+3*i;
            ok&=(upload?ctx->memcpyHtoD(device,host,48):ctx->memcpyDtoH(host,device,48))==0;
        }
        context.releaseContext();
        if(upload && ok) w.actor->markDirty(PxDeformableSurfaceDataFlag::eALL);
        return ok;
#else
        PxVulkanSurfaceHostData data={state,state+3,state+6,3};
        return upload?PxUploadVulkanSurfaceData(*w.actor,data,PxDeformableSurfaceDataFlag::eALL):
                      PxDownloadVulkanSurfaceData(*w.actor,data,PxDeformableSurfaceDataFlag::eALL);
#endif
    };
    if(!transfer(true)) return false;
    const PxVec3 center(.5f,.5f,-.5f*PxAbs(scale.z)-separation);
    auto* mesh=scenesdf::cook(0,false,sdk.getPhysicsInsertionCallback());
    auto* material=sdk.createMaterial(0,0,0);
    w.rigid=sdk.createRigidStatic(PxTransform(center));
    auto* shape=mesh && mesh->getSDF() && w.rigid && material?PxRigidActorExt::createExclusiveShape(*w.rigid,
        PxTriangleMeshGeometry(mesh,PxMeshScale(scale)),*material):nullptr;
    PX_RELEASE(material);
    PX_RELEASE(mesh);
    if(!shape || !w.scene->addActor(*w.rigid)) return false;
    constexpr float dt=1.f/64.f;
    w.scene->simulate(dt);
    if(!w.scene->fetchResults(true) || !transfer(false)) return false;
    // All three vertices have the same mass. Their barycenter contacts a
    // horizontal plane. Rest offset 1/32 requires a uniform +Z translation.
    const float dz=.03125f-separation;
    error=0;
    for(PxU32 i=0;i<3;++i)
    {
        if(!state[i].isFinite() || !state[3+i].isFinite()) return false;
        const PxVec3 position=PxVec3(float(i==1),float(i==2),dz);
        // PGS publishes the displacement over the frame. TGS constrains
        // the barycenter at each substep, so the last substep is stationary.
        const PxVec3 velocity=PxVec3(0,0,mode==0?dz/dt:0.f);
        error=PxMax(error,(state[i].getXYZ()-position).abs().maxElement());
        error=PxMax(error,(state[3+i].getXYZ()-velocity).abs().maxElement());
    }
    std::printf("%u %.2f %.2f %.2f %.9g %.9g %.9g %.9g\n",mode,scale.x,scale.y,scale.z,separation,
        state[0].z,state[3].z,error);
    return true;
}

int main()
{
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef PROBE_CUDA
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef PROBE_CUDA
    auto* ctx=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=ctx && ctx->contextIsValid() && sdk && cpu;
#else
    PxVulkanContextDesc desc;
    desc.enableValidation=true;
    auto* ctx=PxCreateVulkanContext(*foundation,desc);
    bool ok=ctx && sdk && cpu;
#endif
    PxU32 failed=0,total=0;
    for(PxU32 mode=0;ok && mode<2;++mode)
    for(PxU32 sign=0;ok && sign<8;++sign)
    for(PxU32 scaled=0;ok && scaled<2;++scaled)
    for(int step=-1;ok && step<=1;++step)
    {
        const PxVec3 scale((sign&1?-1.f:1.f)*(scaled?1.25f:1.f),sign&2?-1.f:1.f,
                           (sign&4?-1.f:1.f)*(scaled?2.f:1.f));
        float error=0;
        ok=run(*sdk,*ctx,*cpu,mode,scale,float(step)/256.f,error);
        if(ok) { ++total; if(error>1.e-5f) ++failed; }
    }
    std::printf("Cartesian box check %u/%u above 1e-5\n",failed,total);
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    foundation->release();
    return !ok || total!=96?1:failed?2:0;
}
