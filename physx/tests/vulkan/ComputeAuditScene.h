// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <PxPhysicsAPI.h>
#include "RegressionDevice.h"
#include "RegressionAllocation.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace computeAudit {
using namespace physx;

inline void require(bool ok,const char* why)
{
    if(!ok) throw std::runtime_error(why);
}

struct Errors final : PxErrorCallback
{
    std::atomic_bool failed{false};
    void reportError(PxErrorCode::Enum,const char* message,const char*,int) override
    {
        std::fprintf(stderr,"%s\n",message);
        failed=true;
    }
};

struct Host
{
    PxDefaultAllocator allocator;
    Errors& errors;
    PxFoundation* foundation=nullptr;
    PxPhysics* sdk=nullptr;
    PxVulkanContext* ctx=nullptr;
    PxDefaultCpuDispatcher* cpu=nullptr;
    PxMaterial* material=nullptr;
    explicit Host(Errors& e) : errors(e) {}
    void open()
    {
        foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
        require(foundation,"foundation creation");
        sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
        ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
        cpu=PxDefaultCpuDispatcherCreate(2);
        require(sdk && ctx && cpu,"SDK creation");
        regressionDevice::report(*ctx);
        PxSetVulkanComputeStatisticsEnabled(*ctx,true);
        material=sdk->createMaterial(0.f,0.f,0.f);
        require(material,"material creation");
    }
    ~Host()
    {
        PX_RELEASE(material);
        PX_RELEASE(cpu);
        PX_RELEASE(sdk);
        PX_RELEASE(ctx);
        PX_RELEASE(foundation);
    }
};

struct World
{
    static constexpr PxU32 count=5;
    Host& host;
    PxScene* scene=nullptr;
    PxRigidStatic* wall=nullptr;
    PxRigidDynamic* actors[count]={};
    PxShape* shapes[count]={};
    explicit World(Host& h) : host(h) {}
    void add(PxU32 i,float x,float vx)
    {
        auto*& a=actors[i];
        a=host.sdk->createRigidDynamic(PxTransform(x,float(i)*2.f,0.f));
        require(a,"dynamic actor creation");
        shapes[i]=PxRigidActorExt::createExclusiveShape(*a,PxSphereGeometry(.125f),*host.material);
        require(shapes[i],"sphere creation");
        a->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_SPECULATIVE_CCD,true);
        a->setLinearVelocity(PxVec3(vx,0.f,0.f));
        require(scene->addActor(*a),"add CCD body");
    }
    void open(bool tgs,float x,float vx)
    {
        PxSceneDesc desc(host.sdk->getTolerancesScale());
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_DIRECT_GPU_API|PxSceneFlag::eDISABLE_SLEEPING;
        desc.broadPhaseType=PxBroadPhaseType::eGPU;
        desc.cpuDispatcher=host.cpu;
        desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
        desc.filterShader=PxDefaultSimulationFilterShader;
        desc.gravity=PxVec3(0.f);
        scene=PxCreateVulkanScene(*host.sdk,desc,*host.ctx);
        wall=host.sdk->createRigidStatic(PxTransform(PxIdentity));
        require(scene && wall &&
            PxRigidActorExt::createExclusiveShape(*wall,PxBoxGeometry(.125f,12.f,3.f),*host.material),"wall creation");
        require(scene->addActor(*wall),"add wall");
        for(PxU32 i=0;i<count;++i) add(i,x,vx);
    }
    void step(float dt)
    {
        require(scene->simulate(dt) && scene->fetchResults(true),"simulate and fetchResults");
        require(!host.errors.failed,"SDK or Vulkan validation error");
    }
    ~World()
    {
        for(auto*& actor:actors) { PX_RELEASE(actor); }
        PX_RELEASE(wall);
        PX_RELEASE(scene);
    }
};
}
