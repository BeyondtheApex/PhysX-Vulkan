// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#else
#include <PxVulkanDeformableSurface.h>
#include "RegressionDevice.h"
#endif
#include <cstdio>
#include <cstring>
using namespace physx;
#include "SurfaceCases.h"

namespace {
#ifdef TEST_CUDA
using Context=PxCudaContextManager;
#else
using Context=PxVulkanContext;
#endif
using B=PxDeformableBodyFlag;
using F=PxDeformableSurfaceFlag;
constexpr PxU32 n=9,frames=8,width=12*n+8,variants=16;
struct World
{
    PxScene* scene;
    PxDeformableSurface* actor[2]={};
    PxVec4 state[2][3*largestSurface];
    // Keep the original material allocation order stable across captures.
    // See SurfaceFlags.md for the reverse-release CUDA control.
    ~World() { PX_RELEASE(actor[0]); PX_RELEASE(actor[1]); PX_RELEASE(scene); }
    bool transfer(Context& context,PxU32 i,bool upload)
    {
        const auto all=PxDeformableSurfaceDataFlag::eALL;
#ifdef TEST_CUDA
        context.acquireContext();
        auto* cuda=context.getCudaContext();
        PxVec4* fields[]={actor[i]->getPositionInvMassBufferD(),actor[i]->getVelocityBufferD(),actor[i]->getRestPositionBufferD()};
        bool ok=true;
        for(PxU32 k=0;k<3;++k)
        {
            const auto device=reinterpret_cast<CUdeviceptr>(fields[k]);
            auto* host=state[i]+k*n;
            ok&=(upload?cuda->memcpyHtoD(device,host,16*n):cuda->memcpyDtoH(host,device,16*n))==0;
        }
        context.releaseContext();
        if(upload && ok) actor[i]->markDirty(all);
        return ok;
#else
        PX_UNUSED(context);
        PxVulkanSurfaceHostData data={state[i],state[i]+n,state[i]+2*n,n};
        return upload?PxUploadVulkanSurfaceData(*actor[i],data,all):PxDownloadVulkanSurfaceData(*actor[i],data,all);
#endif
    }
};
struct Results
{
    float baseline[2][frames][width];
    PxU32 checked=0,over=0;
    float maxError=0;
    bool record(FILE* file,World& world,PxU32 scenario,PxU32 i,PxU32 frame,float& difference)
    {
        auto* actor=world.actor[i];
        const auto b=actor->getWorldBounds(1.f);
        if(b.isEmpty() || !b.isValid()) return false;
        const float stats[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                             actor->getWakeCounter(),float(actor->isSleeping())};
        float row[width];
        std::memcpy(row,world.state[i],48*n);
        std::memcpy(row+12*n,stats,sizeof(stats));
        for(PxU32 k=0;k<width;++k)
        {
            if(!PxIsFinite(row[k])) return false;
            if(!scenario) baseline[i][frame][k]=row[k];
            difference=PxMax(difference,PxAbs(row[k]-baseline[i][frame][k]));
        }
        checked+=width;
#ifdef TEST_CUDA
        return std::fwrite(row,sizeof(row),1,file)==1;
#else
        float expected[width];
        if(std::fread(expected,sizeof(expected),1,file)!=1) return false;
        for(PxU32 k=0;k<width;++k)
        {
            if(!PxIsFinite(expected[k])) return false;
            const float error=PxAbs(row[k]-expected[k]);
            maxError=PxMax(maxError,error);
            if(error>1.e-5f && !over++)
                std::printf("first mismatch case=%u actor=%u frame=%u slot=%u CUDA %.9g Vulkan %.9g\n",
                            scenario,i,frame,k,expected[k],row[k]);
        }
        return true;
#endif
    }
};

bool configure(PxDeformableSurface& actor,PxU32 variant,bool single)
{
    const bool kinematic=(variant&1)!=0,anisotropic=(variant&2)!=0,speculative=(variant&4)!=0;
    if(single)
    {
        actor.setDeformableBodyFlag(B::eKINEMATIC,kinematic);
        actor.setDeformableBodyFlag(B::eENABLE_SPECULATIVE_CCD,speculative);
        actor.setDeformableSurfaceFlag(F::eUSE_ANISOTROPIC_MODEL,anisotropic);
    }
    else
    {
        PxDeformableBodyFlags body=B::eDISABLE_SELF_COLLISION;
        if(kinematic) body|=B::eKINEMATIC;
        if(speculative) body|=B::eENABLE_SPECULATIVE_CCD;
        actor.setDeformableBodyFlags(body);
        actor.setDeformableSurfaceFlags(anisotropic?PxDeformableSurfaceFlags(F::eUSE_ANISOTROPIC_MODEL):PxDeformableSurfaceFlags());
    }
    return actor.getDeformableSurfaceFlags().isSet(F::eUSE_ANISOTROPIC_MODEL)==anisotropic &&
           actor.getDeformableBodyFlags().isSet(B::eENABLE_SPECULATIVE_CCD)==speculative &&
           actor.getDeformableBodyFlags().isSet(B::eKINEMATIC)==kinematic;
}

bool edit(PxDeformableSurface& actor,PxU32 scenario)
{
    PxDeformableSurfaceMaterial* materials[2]={};
    if(actor.getShape()->getDeformableSurfaceMaterials(materials,2)!=2) return false;
    auto& m=*materials[0];
    switch(scenario)
    {
    case 8: m.setBendingStiffness(1234.f); return m.getBendingStiffness()==1234.f;
    case 9: m.setBendingDamping(.75f); return m.getBendingDamping()==.75f;
    case 10: m.setThickness(.0625f); return m.getThickness()==.0625f;
    case 11: m.setYoungsModulus(3072.f); return m.getYoungsModulus()==3072.f;
    case 12: m.setPoissons(.375f); return m.getPoissons()==.375f;
    case 13: m.setElasticityDamping(.5f); return m.getElasticityDamping()==.5f;
    case 14: actor.setDeformableSurfaceFlag(F::eENABLE_FLATTENING,true); return actor.getDeformableSurfaceFlags().isSet(F::eENABLE_FLATTENING);
    case 15:
        actor.setLinearDamping(.25f);
        actor.setMaxLinearVelocity(.5f);
        actor.setMaxDepenetrationVelocity(.75f);
        actor.setSleepThreshold(.03125f);
        actor.setSettlingThreshold(.125f);
        actor.setSettlingDamping(.25f);
        return actor.getLinearDamping()==.25f && actor.getMaxLinearVelocity()==.5f &&
               actor.getMaxDepenetrationVelocity()==.75f && actor.getSleepThreshold()==.03125f &&
               actor.getSettlingThreshold()==.125f && actor.getSettlingDamping()==.25f;
    default: return true;
    }
}
bool run(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,FILE* file,PxU32 mode,PxU32 count,PxU32 scenario,Results& results)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    setupSurfaceScene(desc,mode);
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    World world{sdk.createScene(desc)};
#else
    World world{PxCreateVulkanScene(sdk,desc,context)};
#endif
    if(!world.scene || surfaceCount(mode)!=n || surfaceFrames(mode)!=frames) return false;
    const PxU32 flags=scenario<8?scenario:0;
    for(PxU32 i=0;i<count;++i)
    {
#ifdef TEST_CUDA
        auto* actor=world.actor[i]=sdk.createDeformableSurface(context);
#else
        auto* actor=world.actor[i]=PxCreateVulkanDeformableSurface(sdk,context);
#endif
        if(!actor || !configure(*actor,flags,true) || !setupSurface(sdk,*actor,*world.scene,mode,world.state[i]) ||
           !configure(*actor,flags,false)) return false;
        for(PxU32 j=0;j<n;++j) world.state[i][j].z+=4.f*i;
        if(!world.transfer(context,i,true)) return false;
    }
    float difference=0;
    for(PxU32 f=0;f<frames;++f)
    {
        for(PxU32 i=0;i<count;++i)
        {
            auto& actor=*world.actor[i];
            if(f==3 && !edit(actor,scenario)) return false;
            if(f==4 && !configure(actor,0,true)) return false;
            if(f==6 && scenario<8 && !configure(actor,flags,false)) return false;
            surfaceWake(actor,mode,f);
        }
        if(!world.scene->simulate(1.f/64.f) || !world.scene->fetchResults(true)) return false;
        for(PxU32 i=0;i<count;++i)
            if(!world.transfer(context,i,false) || !results.record(file,world,scenario,i,f,difference)) return false;
    }
    // The control is simulated anew for each solver and actor count. A
    // frozen surface, or a test that accidentally misses a live edit, fails.
    const bool changes=(scenario>=10 && scenario<=13) || scenario==15;
    if((difference>1.e-5f)!=changes || world.state[0][0].y==2.f)
    {
        std::printf("mode %u count %u case %u unexpected change %.9g\n",mode,count,scenario,difference);
        return false;
    }
    return true;
}
}
int main(int argc,char** argv)
{
#ifdef TEST_CUDA
    if(argc!=2) return 1;
    constexpr auto flags="wbx";
#else
    if(!regressionDevice::parse(argc,argv,2)) return 1;
    constexpr auto flags="rb";
#endif
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback error;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,error);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    struct Hook final : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=context && context->contextIsValid();
#else
    regressionDevice::config.enableValidation=true;
    auto* context=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(context) regressionDevice::report(*context);
    bool ok=context!=nullptr;
#endif
    FILE* file=nullptr;
    ok=ok && sdk && cpu && !fopen_s(&file,argv[1],flags);
    Results results;
    for(PxU32 count=1;count<=2;++count)
        for(PxU32 mode=68;mode<=69;++mode)
            for(PxU32 scenario=0;ok && scenario<variants;++scenario)
                ok=run(*sdk,*context,*cpu,file,mode,count,scenario,results);
#ifndef TEST_CUDA
    ok=ok && std::fgetc(file)==EOF && !std::ferror(file);
#endif
    if(file && std::fclose(file)) ok=false;
    if(cpu) cpu->release();
    if(context) context->release();
    if(sdk) sdk->release();
    foundation->release();
    std::printf("surface-flags values=%u over=%u max=%.9g\n",results.checked,results.over,results.maxError);
    if(!ok || results.checked!=6*variants*frames*width) return 1;
    return results.over?2:0;
}
