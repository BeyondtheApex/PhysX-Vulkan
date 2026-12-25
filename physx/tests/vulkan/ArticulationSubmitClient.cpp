// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include "RegressionAllocation.h"
#include "RegressionDevice.h"
#include "SDFCook.h"
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

using namespace physx;
namespace {
using Op=PxArticulationGPUAPIComputeType;
constexpr PxU32 count=3,cols=7,words=count*(cols*cols+7*cols+6)+4;
constexpr Op::Enum operations[]={Op::eDENSE_JACOBIANS,Op::eMASS_MATRICES,Op::eGRAVITY_COMPENSATION,
    Op::eARTICULATION_COMS_WORLD_FRAME,Op::eARTICULATION_COMS_ROOT_FRAME,Op::eCENTROIDAL_MOMENTUM_MATRICES,
    Op::eCENTROIDAL_MOMENTUM_MATRICES,Op::eMASS_MATRICES};
constexpr PxU32 jobs=sizeof(operations)/sizeof(operations[0]);

PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return PxFilterFlags();
}

struct Fixture
{
    PxScene* scene=nullptr;
    PxRigidDynamic* bodies[2]={};
    PxRigidStatic* stops[2]={};
    PxMaterial* poseMaterial=nullptr;
    PxD6Joint* joint=nullptr;
    PxArticulationReducedCoordinate* trees[2]={};
    RegressionAllocation host,ids,src,dst;
    VkDevice device=VK_NULL_HANDLE;
    VkSemaphore chain[jobs+1]={};
    VkCommandPool pool=VK_NULL_HANDLE;
    VkCommandBuffer producer=VK_NULL_HANDLE,consumer=VK_NULL_HANDLE;
    VkFence end=VK_NULL_HANDLE;
    VkSemaphore gate=VK_NULL_HANDLE;
    ~Fixture()
    {
        if(device) vkDeviceWaitIdle(device);
        PX_RELEASE(joint);
        PX_RELEASE(poseMaterial);
        for(auto& stop:stops) PX_RELEASE(stop);
        for(auto& body:bodies) PX_RELEASE(body);
        for(auto& tree:trees) PX_RELEASE(tree);
        PX_RELEASE(scene);
        if(pool) vkDestroyCommandPool(device,pool,nullptr);
        if(gate) vkDestroySemaphore(device,gate,nullptr);
        if(end) vkDestroyFence(device,end,nullptr);
        for(auto s:chain) if(s) vkDestroySemaphore(device,s,nullptr);
    }

    bool setup(PxPhysics& sdk,PxCpuDispatcher& cpu,PxVulkanContext& ctx,bool direct=false,bool clamp=false)
    {
        const auto d=PxGetVulkanDevice(ctx);
        device=d.device;
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.cpuDispatcher=&cpu;
        desc.gravity=PxVec3(0,-2,0);
        desc.filterShader=filter;
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
        if(direct) desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API|PxSceneFlag::eDISABLE_SLEEPING;
        desc.broadPhaseType=PxBroadPhaseType::eGPU;
        scene=PxCreateVulkanScene(sdk,desc,ctx);
        if(!scene) return false;
        for(PxU32 i=0;i<2;++i)
        {
            auto* tree=trees[i]=sdk.createArticulationReducedCoordinate();
            if(!tree) return false;
            tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,i==0);
            auto* root=tree->createLink(nullptr,PxTransform(PxVec3(4.f*i,0,0)));
            auto* link=root?tree->createLink(root,PxTransform(PxVec3(4.f*i+1,0,0))):nullptr;
            if(!link) return false;
            root->setMass(2);
            link->setMass(2);
            auto* inbound=link->getInboundJoint();
            inbound->setJointType(clamp?PxArticulationJointType::eREVOLUTE:PxArticulationJointType::ePRISMATIC);
            inbound->setMotion(clamp?PxArticulationAxis::eTWIST:PxArticulationAxis::eY,PxArticulationMotion::eFREE);
            if(clamp) inbound->setMaxJointVelocity(PxArticulationAxis::eTWIST,.75f);
            inbound->setParentPose(PxTransform(PxVec3(1,0,0)));
            if(!scene->addArticulation(*tree)) return false;
        }
        const VkDeviceSize bytes=4*words*jobs;
        if(!host.init(d,32,true) || !ids.init(d,32,false) || !src.init(d,bytes,true) || !dst.init(d,bytes,false))
            return false;
        auto* it=static_cast<PxU32*>(host.mapped);
        it[0]=it[2]=trees[0]->getGPUIndex();
        it[1]=trees[1]->getGPUIndex();
        it[3]=PX_MAX_U32;
        VkSemaphoreCreateInfo si={};
        si.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        for(auto& s:chain) if(vkCreateSemaphore(device,&si,nullptr,&s)!=VK_SUCCESS) return false;
        if(PxGetVulkanDeviceCapabilities(ctx).enabledFeatures&PxVulkanDeviceFeature::eTIMELINE_SEMAPHORE)
        {
            VkSemaphoreTypeCreateInfo timeline={};
            timeline.sType=VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
            timeline.semaphoreType=VK_SEMAPHORE_TYPE_TIMELINE;
            si.pNext=&timeline;
            if(vkCreateSemaphore(device,&si,nullptr,&gate)!=VK_SUCCESS) return false;
        }
        else std::puts("Timeline semaphore unavailable, testing binary chain without delayed producer");
        VkFenceCreateInfo fi={};
        fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkCommandPoolCreateInfo pi={};
        pi.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pi.queueFamilyIndex=d.queueFamily;
        if(vkCreateFence(device,&fi,nullptr,&end)!=VK_SUCCESS ||
           vkCreateCommandPool(device,&pi,nullptr,&pool)!=VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo ci={};
        ci.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ci.commandPool=pool;
        ci.commandBufferCount=1;
        ci.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        VkCommandBufferBeginInfo begin={};
        begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if(vkAllocateCommandBuffers(device,&ci,&producer)!=VK_SUCCESS ||
           vkAllocateCommandBuffers(device,&ci,&consumer)!=VK_SUCCESS ||
           vkBeginCommandBuffer(producer,&begin)!=VK_SUCCESS) return false;
        VkBufferCopy copy={0,0,32};
        vkCmdCopyBuffer(producer,host.buffer,ids.buffer,1,&copy);
        copy.size=bytes;
        vkCmdCopyBuffer(producer,src.buffer,dst.buffer,1,&copy);
        VkMemoryBarrier ready={};
        ready.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        ready.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        ready.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(producer,VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,1,&ready,0,nullptr,0,nullptr);
        if(vkEndCommandBuffer(producer)!=VK_SUCCESS || vkBeginCommandBuffer(consumer,&begin)!=VK_SUCCESS) return false;
        vkCmdCopyBuffer(consumer,dst.buffer,src.buffer,1,&copy);
        return vkEndCommandBuffer(consumer)==VK_SUCCESS;
    }

    PxVulkanArticulationCompute request(PxU32 job,bool async) const
    {
        PxVulkanArticulationCompute r;
        r.type=operations[job];
        r.count=count;
        r.indices=async?ids.buffer:host.buffer;
        r.indexBytes=16;
        r.indexOffset=job==jobs-1?4:0;
        r.data=async?dst.buffer:src.buffer;
        r.dataBytes=4*words*jobs;
        r.statusOffset=4*words*job;
        r.dataOffset=r.statusOffset+8;
        if(async) { r.wait=chain[job]; r.signal=chain[job+1]; }
        return r;
    }

    bool verify(PxVulkanContext& ctx,bool edited)
    {
        if(edited)
        {
            *static_cast<float*>(src.mapped)=.25f;
            PxVulkanArticulationWrite w;
            w.type=PxArticulationGPUAPIWriteType::eJOINT_POSITION;
            w.count=1;
            w.indices=host.buffer;
            w.indexBytes=16;
            w.data=src.buffer;
            w.dataBytes=4;
            if(!PxSetVulkanArticulationData(*scene,ctx,w) ||
               PxSubmitVulkanArticulationData(*scene,ctx,request(0,true))) return false;
            auto update=request(0,false);
            update.type=Op::eUPDATE_KINEMATIC;
            update.count=1;
            if(!PxComputeVulkanArticulationData(*scene,ctx,update)) return false;
        }
        PxU32 expected[jobs][words],seed[jobs][words];
        std::memset(seed,0xcd,sizeof(seed));
        std::memcpy(src.mapped,seed,sizeof(seed));
        for(PxU32 j=0;j<jobs;++j)
        {
            auto r=request(j,false);
            if(r.type==Op::eCENTROIDAL_MOMENTUM_MATRICES)
            {
                auto* input=seed[j]+2;
                std::memcpy(input,expected[1]+2,4*count*cols*cols);
                std::memset(input+count*cols*cols,0,4*count*cols);
                // Poison the floating tree's total mass in the penultimate job.
                if(j==jobs-2) input[cols*cols+2*cols+2]=0x7fc00000u;
                std::memcpy(static_cast<PxU32*>(src.mapped)+words*j,seed[j],4*words);
            }
            const PxU32 status=j==jobs-1?1u<<24:(j==jobs-2?1u<<26:0);
            if(PxComputeVulkanArticulationData(*scene,ctx,r)!=(status==0)) return false;
            std::memcpy(expected[j],static_cast<PxU32*>(src.mapped)+words*j,4*words);
            if(expected[j][0]!=status) return false;
            if(status && std::memcmp(expected[j]+1,seed[j]+1,4*(words-1))) return false;
        }
        // Analytic checks for the fixed prismatic axis, mass and gravity.
        auto value=[&](PxU32 i,PxU32 k){
            float x;
            std::memcpy(&x,&expected[i][k+2],4);
            return x;
        };
        if(value(0,1)!=1 || value(1,0)!=2 || value(2,0)!=4 || value(3,0)!=.5f ||
           value(3,1)!=(edited?.125f:0.f) || value(3,3)!=4.5f || value(4,3)!=.5f) return false;
        std::memcpy(src.mapped,seed,sizeof(seed));

        if(!submitBatch(ctx,!edited,1,[&](bool delayed) {
            bool ok=true;
            auto reject=[&](const PxVulkanArticulationCompute& r){return !PxSubmitVulkanArticulationData(*scene,ctx,r);};
            auto r=request(0,true);
            r.signal=VK_NULL_HANDLE;
            ok=reject(r);
            r=request(0,true); r.type=Op::eUPDATE_KINEMATIC;
            ok=ok && reject(r) && !PxSubmitVulkanArticulationUpdateAndCompute(*scene,ctx,r);
            r.type=Op::eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION;
            ok=ok && reject(r);
            r=request(0,true); r.statusOffset=VK_WHOLE_SIZE;
            ok=ok && reject(r);
            PxU32 untouched=0;
            r=request(0,true); r.completionStatus=&untouched;
            ok=ok && reject(r) && !untouched;
            r=request(0,true); r.signal=r.wait;
            ok=ok && reject(r);
            // No binary waits may depend on an unresolved timeline signal.
            // Use the producer barrier for this round and join all signals
            // once the timeline has advanced. The next round chains binaries.
            for(PxU32 j=0;j<jobs && ok;++j)
            {
                r=request(j,true);
                if(delayed) r.wait=VK_NULL_HANDLE;
                ok=PxSubmitVulkanArticulationData(*scene,ctx,r);
            }
            return ok;
        })) return false;
        if(std::memcmp(src.mapped,expected,sizeof(expected))) return false;
        std::printf("Articulation submit %s, %u jobs, %zu output bytes identical\n",
                    edited?"after edit":"initial",jobs,sizeof(expected));
        return true;
    }

    bool rigid(PxPhysics& sdk,PxVulkanContext& ctx)
    {
        for(PxU32 i=0;i<2;++i)
        {
            auto* body=bodies[i]=sdk.createRigidDynamic(PxTransform(8.f+float(i),0,0));
            if(!body || !scene->addActor(*body)) return false;
        }
        // Exercise both host edits and the previous solver's resident rows.
        if(!scene->simulate(1.f/64.f) || !scene->fetchResults(true)) return false;
        auto* it=static_cast<PxU32*>(host.mapped);
        it[0]=it[2]=bodies[0]->getGPUIndex();
        it[1]=bodies[1]->getGPUIndex();
        it[3]=PX_MAX_U32;
        auto query=[&](PxU32 j,bool async) {
            PxVulkanRigidRead r;
            r.count=count;
            r.indices=async?ids.buffer:host.buffer;
            r.indexBytes=16;
            r.indexOffset=j==jobs-1?4:0;
            r.data=async?dst.buffer:src.buffer;
            r.dataBytes=4*words*jobs;
            r.statusOffset=4*words*j;
            r.offsets[0]=r.statusOffset+8;
            r.offsets[1]=r.offsets[0]+count*sizeof(PxTransform);
            r.offsets[2]=r.offsets[1]+count*sizeof(PxVec3);
            if(async) { r.wait=chain[j]; r.signal=chain[j+1]; }
            return r;
        };
        for(PxU32 round=0;round<2;++round)
        {
            auto edit=[&](PxU32 j) {
                bodies[0]->setLinearVelocity(PxVec3(float(j+1),float(round),0));
                bodies[0]->setAngularVelocity(PxVec3(0,0,-float(j+1)));
            };
            PxU32 expected[jobs][words];
            std::memset(src.mapped,0xcd,sizeof(expected));
            for(PxU32 j=0;j<jobs;++j)
            {
                edit(j);
                const auto r=query(j,false);
                const bool valid=j!=jobs-1;
                if(PxGetVulkanRigidDynamicData(*scene,ctx,r)!=valid) return false;
                std::memcpy(expected[j],static_cast<PxU32*>(src.mapped)+words*j,4*words);
                if(expected[j][0]!=(valid?0u:1u<<24)) return false;
                if(!valid)
                {
                    for(PxU32 k=1;k<words;k++) if(expected[j][k]!=0xcdcdcdcdu) return false;
                    continue;
                }
                PxVec3 v;
                std::memcpy(&v,expected[j]+2+7*count,sizeof(v));
                if(v!=PxVec3(float(j+1),float(round),0)) return false;
            }
            std::memset(src.mapped,0xcd,sizeof(expected));
            if(!submitBatch(ctx,!round,2,[&](bool delayed) {
                for(PxU32 j=0;j<jobs;++j)
                {
                    edit(j);
                    auto r=query(j,true);
                    if(delayed) r.wait=VK_NULL_HANDLE;
                    auto invalid=r;
                    invalid.statusOffset=r.offsets[0];
                    if(PxGetVulkanRigidDynamicData(*scene,ctx,invalid) ||
                       !PxGetVulkanRigidDynamicData(*scene,ctx,r)) return false;
                }
                return true;
            }) || std::memcmp(src.mapped,expected,sizeof(expected))) return false;
            std::printf("Rigid submit round %u, %u snapshots, %zu output bytes identical\n",
                        round,jobs,sizeof(expected));
        }
        return scene->simulate(1.f/64.f) && scene->fetchResults(true);
    }

    bool reports(PxPhysics& sdk,PxVulkanContext& ctx)
    {
        auto* material=sdk.createMaterial(.2f,.2f,0.f);
        if(!material) return false;
        bool shapes=true;
        for(PxU32 i=0;i<2;++i)
        {
            bodies[i]->setGlobalPose(PxTransform(8.f+.25f*i,0,0));
            bodies[i]->setLinearVelocity(PxVec3(0.f));
            bodies[i]->setAngularVelocity(PxVec3(0.f));
            shapes &= PxRigidActorExt::createExclusiveShape(*bodies[i],PxSphereGeometry(.125f),*material)!=nullptr;
        }
        material->release();
        if(!shapes) return false;
        const PxTransform arm(.25f,0,0);
        joint=PxD6JointCreate(sdk,nullptr,bodies[0]->getGlobalPose()*arm,bodies[0],arm);
        if(!joint || !scene->simulate(1.f/64.f) || !scene->fetchResults(true)) return false;
        auto* it=static_cast<PxU32*>(host.mapped);
        it[0]=it[1]=it[2]=joint->getGPUIndex();
        it[3]=PX_MAX_U32;
        auto read=[&](PxU32 j,bool async,bool delayed) {
            const auto signal=async?chain[j+1]:VK_NULL_HANDLE;
            const auto wait=async && !delayed?chain[j]:VK_NULL_HANDLE;
            const auto data=async?dst.buffer:src.buffer;
            const VkDeviceSize base=4*words*j;
            if(j%2)
            {
                PxVulkanD6Read r;
                r.count=count;
                r.indices=async?ids.buffer:host.buffer;
                r.indexBytes=16;
                r.indexOffset=j==jobs-1?4:0;
                r.data=data; r.dataBytes=base+4*words;
                r.statusOffset=base;
                r.offsets[0]=base+16;
                r.offsets[1]=base+64;
                r.wait=wait; r.signal=signal;
                return PxGetVulkanD6JointData(*scene,ctx,r)==(async || j!=jobs-1);
            }
            PxVulkanContactRead r;
            r.data=data; r.dataBytes=base+4*words;
            r.byteOffset=base;
            r.maxPairs=j==2?0:1;
            r.includeModified=(j&4)!=0;
            r.wait=wait; r.signal=signal;
            return PxCopyVulkanContactData(*scene,ctx,r)==(async || j!=2);
        };
        for(PxU32 round=0;round<2;++round)
        {
            PxU32 expected[jobs][words];
            std::memset(src.mapped,0xcd,sizeof(expected));
            for(PxU32 j=0;j<jobs;++j) if(!read(j,false,false)) return false;
            std::memcpy(expected,src.mapped,sizeof(expected));
            if(expected[0][0] || expected[0][1]!=1 || expected[2][0]!=1 ||
               expected[1][0] || expected[jobs-1][0]!=(1u<<24)) return false;
            PxVec3 force,torque;
            joint->getConstraint()->getForce(force,torque);
            if(force.isZero() || std::memcmp(&force,expected[1]+4,12) ||
               std::memcmp(&torque,expected[1]+16,12)) return false;
            std::memset(src.mapped,0xcd,sizeof(expected));
            if(!submitBatch(ctx,!round,3,[&](bool delayed) {
                for(PxU32 j=0;j<jobs;++j) if(!read(j,true,delayed)) return false;
                return true;
            }) || std::memcmp(src.mapped,expected,sizeof(expected))) return false;
            std::printf("Contact and D6 submit round %u, %u snapshots, %zu output bytes identical\n",
                        round,jobs,sizeof(expected));
            if(!scene->simulate(1.f/64.f) || !scene->fetchResults(true)) return false;
        }
        return true;
    }

    bool linkReads(PxVulkanContext& ctx)
    {
        using Type=PxArticulationGPUAPIReadType;
        constexpr Type::Enum types[]={Type::eJOINT_POSITION,Type::eJOINT_VELOCITY,Type::eLINK_GLOBAL_POSE,
            Type::eROOT_LINEAR_VELOCITY,Type::eLINK_LINEAR_ACCELERATION,Type::eLINK_INCOMING_JOINT_FORCE,
            Type::eJOINT_TARGET_POSITION,Type::eLINK_GLOBAL_POSE};
        static_assert(PX_ARRAY_SIZE(types)==jobs,"one query per output range");
        auto* it=static_cast<PxU32*>(host.mapped);
        it[0]=it[2]=trees[0]->getGPUIndex();
        it[1]=trees[1]->getGPUIndex();
        it[3]=PX_MAX_U32;
        auto read=[&](PxU32 j,bool async,bool delayed) {
            const auto q=request(j,async);
            PxVulkanArticulationRead r;
            r.type=types[j];
            r.count=q.count;
            r.indices=q.indices;
            r.indexBytes=q.indexBytes;
            r.indexOffset=q.indexOffset;
            r.data=q.data;
            r.dataBytes=q.dataBytes;
            r.dataOffset=q.dataOffset;
            r.statusOffset=q.statusOffset;
            r.wait=delayed?VK_NULL_HANDLE:q.wait;
            r.signal=q.signal;
            auto invalid=r;
            invalid.statusOffset=r.dataOffset;
            if(PxGetVulkanArticulationData(*scene,ctx,invalid)) return false;
            return PxGetVulkanArticulationData(*scene,ctx,r)==(async || j!=jobs-1);
        };
        for(PxU32 round=0;round<2;++round)
        {
            PxU32 expected[jobs][words];
            std::memset(src.mapped,0xcd,sizeof(expected));
            for(PxU32 j=0;j<jobs;++j)
            {
                if(!read(j,false,false)) return false;
                std::memcpy(expected[j],static_cast<PxU32*>(src.mapped)+words*j,4*words);
                if(expected[j][0]!=(j==jobs-1?1u<<24:0)) return false;
            }
            for(PxU32 k=1;k<words;++k) if(expected[jobs-1][k]!=0xcdcdcdcdu) return false;
            std::memset(src.mapped,0xcd,sizeof(expected));
            if(!submitBatch(ctx,!round,4,[&](bool delayed) {
                for(PxU32 j=0;j<jobs;++j) if(!read(j,true,delayed)) return false;
                return true;
            }) || std::memcmp(src.mapped,expected,sizeof(expected))) return false;
            std::printf("Articulation read round %u, %u snapshots, %zu output bytes identical\n",
                        round,jobs,sizeof(expected));
            if(!scene->simulate(1.f/64.f) || !scene->fetchResults(true)) return false;
        }
        return true;
    }

    bool sdfReads(PxPhysics& sdk,PxVulkanContext& ctx)
    {
        struct Fields
        {
            PxRigidStatic* actors[2]={};
            PxShape* shapes[2]={};
            ~Fields() { for(auto* actor:actors) PX_RELEASE(actor); }
        } fields;
        for(PxU32 i=0;i<2;++i)
        {
            auto* actor=fields.actors[i]=sdk.createRigidStatic(PxTransform(30.f,0,0));
            auto* mesh=scenesdf::cook(i,i!=0,sdk.getPhysicsInsertionCallback());
            auto* mat=sdk.createMaterial(.1f,.1f,0.f);
            auto* shape=fields.shapes[i]=mesh && mat && mesh->getSDF()?
                sdk.createShape(PxTriangleMeshGeometry(mesh),*mat,true):nullptr;
            PX_RELEASE(mesh);
            PX_RELEASE(mat);
            const bool ok=actor && shape && actor->attachShape(*shape);
            PX_RELEASE(shape);
            if(!ok) return false;
        }
        if(!scene->addActor(*fields.actors[0])) return false;
        auto* it=static_cast<PxU32*>(host.mapped);
        it[0]=fields.shapes[0]->getGPUIndex();
        if(it[0]==PX_MAX_U32) return false;
        it[1]=1;
        it[2]=PX_MAX_U32;
        it[3]=2;
        const PxVec4 point(.875f,0,0,0);
        std::memcpy(it+4,&point,sizeof(point));
        auto change=[&](PxU32 i) {
            scene->removeActor(*fields.actors[1-i]);
            return scene->addActor(*fields.actors[i]) && fields.shapes[i]->getGPUIndex()==it[0];
        };
        auto read=[&](PxU32 j,bool async,bool delayed) {
            if(j==4 && !change(1)) return false;
            PxVulkanSDFQuery r;
            r.input=async?ids.buffer:host.buffer;
            r.inputBytes=32;
            r.output=async?dst.buffer:src.buffer;
            r.outputBytes=4*words*jobs;
            r.count=r.maxPointCount=1;
            r.indices=j==2?8:0;
            r.counts=j==6?12:4;
            r.points=16;
            r.statusOffset=4*words*j;
            r.results=r.statusOffset+16;
            if(async) { r.wait=delayed?VK_NULL_HANDLE:chain[j]; r.signal=chain[j+1]; }
            return PxEvaluateVulkanSDFDistances(*scene,ctx,r)==(async || (j!=2 && j!=6));
        };
        for(PxU32 round=0;round<2;++round)
        {
            PxU32 expected[jobs][words];
            std::memset(src.mapped,0xcd,sizeof(expected));
            for(PxU32 j=0;j<jobs;++j)
            {
                if(!read(j,false,false)) return false;
                std::memcpy(expected[j],static_cast<PxU32*>(src.mapped)+words*j,4*words);
                const PxU32 status=j==2?1u<<24:j==6?1u<<25:0;
                if(expected[j][0]!=status) return false;
                if(status) for(PxU32 k=1;k<words;++k) if(expected[j][k]!=0xcdcdcdcdu) return false;
            }
            if(!std::memcmp(expected[0]+4,expected[4]+4,16) || !change(0)) return false;
            std::memset(src.mapped,0xcd,sizeof(expected));
            if(!submitBatch(ctx,!round,5,[&](bool delayed) {
                for(PxU32 j=0;j<jobs;++j) if(!read(j,true,delayed)) return false;
                return true;
            }) || std::memcmp(src.mapped,expected,sizeof(expected)) || !change(0)) return false;
            std::printf("SDF read round %u, %u snapshots, %zu output bytes identical\n",
                        round,jobs,sizeof(expected));
        }
        return true;
    }

    bool poseWrites(PxPhysics& sdk,PxVulkanContext& ctx)
    {
        poseMaterial=sdk.createMaterial(0.f,0.f,0.f);
        if(!poseMaterial) return false;
        auto add=[&](PxU32 i) {
            auto* body=bodies[i]=sdk.createRigidDynamic(PxTransform(24.f+4*i,0,0));
            return body && PxRigidActorExt::createExclusiveShape(*body,PxSphereGeometry(.5f),*poseMaterial) &&
                   scene->addActor(*body);
        };
        for(PxU32 i=0;i<2;++i)
        {
            auto* stop=stops[i]=sdk.createRigidStatic(PxTransform(12.f+4*i,0,0));
            if(!stop || !PxRigidActorExt::createExclusiveShape(*stop,PxSphereGeometry(.5f),*poseMaterial) ||
               !scene->addActor(*stop) || !add(i)) return false;
        }
        auto step=[&]() { return scene->simulate(1.f/64.f) && scene->fetchResults(true); };
        if(!step()) return false;
        auto* it=static_cast<PxU32*>(host.mapped);
        auto* data=static_cast<PxU32*>(src.mapped);
        const PxTransform targets[]={PxTransform(12.75f,0,0),PxTransform(16.75f,0,0)};
        for(PxU32 round=0;round<3;++round)
        {
            it[0]=it[2]=bodies[0]->getGPUIndex();
            it[1]=bodies[1]->getGPUIndex();
            std::memset(data,0,4*words*jobs);
            for(PxU32 j=0;j<jobs;++j)
            {
                data[j*words]=PX_MAX_U32;
                if(j==3 || j==7) continue;
                const PxTransform pose=j==5 ? PxTransform(32,0,0) : targets[j==1?1:0];
                for(PxU32 k=0;k<(j==2?3u:1u);++k) std::memcpy(data+j*words+2+7*k,&pose,sizeof(pose));
            }
            data[4*words+5]=0; // zero-length quaternion
            auto batch=[&](bool delayed)
            {
                for(PxU32 j=0;j<jobs;++j)
                {
                    const auto q=request(j,true);
                    auto setup=[&](auto& r) {
                        r.indices=q.indices;
                        r.indexBytes=q.indexBytes;
                        r.data=q.data;
                        r.dataBytes=q.dataBytes;
                        r.statusOffset=q.statusOffset;
                        r.offsets[0]=q.dataOffset;
                        r.wait=delayed?VK_NULL_HANDLE:q.wait;
                        r.signal=q.signal;
                    };
                    if(j==3 || j==7)
                    {
                        PxVulkanRigidRead r;
                        setup(r);
                        r.count=2;
                        if(!PxGetVulkanRigidDynamicData(*scene,ctx,r)) return false;
                        continue;
                    }
                    PxVulkanRigidWrite w;
                    setup(w);
                    w.count=1;
                    w.indexOffset=j==1?4:0;
                    w.offsets[1]=q.dataOffset+128;
                    if(j==2) w.count=3;
                    if(!PxSubmitVulkanRigidDynamicWrite(*scene,ctx,w)) return false;
                }
                // The old descriptor and queued pose must not cross a
                // release and ID recycle, even before the producer runs.
                if(round==1)
                {
                    PxShape* shape=nullptr;
                    if(bodies[1]->getShapes(&shape,1)!=1) return false;
                    const PxU32 oldShape=shape->getGPUIndex();
                    PX_RELEASE(bodies[1]);
                    if(!add(1) || bodies[1]->getShapes(&shape,1)!=1) return false;
                    std::printf("Rigid pose reuse: body %u -> %u, shape %u -> %u\n",
                                it[1],bodies[1]->getGPUIndex(),oldShape,shape->getGPUIndex());
                    if(oldShape==PX_MAX_U32 ||
                       oldShape!=shape->getGPUIndex()) return false;
                }
                return true;
            };
            if(!submitBatch(ctx,round!=0,round+1,batch,round==2)) return false;
            for(PxU32 j=0;j<jobs;++j)
                if(data[j*words]!=(j==2?1u<<25:j==4?1u<<26:0)) return false;
            for(PxU32 j:{3u,7u}) if(std::memcmp(data+j*words+2,targets,sizeof(targets))) return false;
            if(round!=2)
            {
                const PxU32 oldBody=it[1];
                it[1]=bodies[1]->getGPUIndex();
                if(!step()) return false;
                PxVulkanRigidRead r;
                r.count=2;
                r.indices=host.buffer;
                r.indexBytes=8;
                r.data=src.buffer;
                r.dataBytes=64;
                r.offsets[0]=0;
                if(!PxGetVulkanRigidDynamicData(*scene,ctx,r)) return false;
                PxTransform after[2];
                std::memcpy(after,data,sizeof(after));
                if(!(after[0].p.x>targets[0].p.x) ||
                   !(round==1?after[1].p.x==28.f:after[1].p.x>targets[1].p.x)) return false;
                if(round==1)
                {
                    // Shape IDs recycle immediately. The island allocator
                    // can defer reuse of a body node through one solve.
                    if(it[1]!=oldBody)
                    {
                        PX_RELEASE(bodies[1]);
                        if(!add(1) || !step()) return false;
                        it[1]=bodies[1]->getGPUIndex();
                    }
                    std::printf("Rigid pose recycled node %u -> %u\n",oldBody,it[1]);
                    if(it[1]!=oldBody || !PxGetVulkanRigidDynamicData(*scene,ctx,r)) return false;
                    std::memcpy(after,data,sizeof(after));
                    if(after[1].p.x!=28.f) return false;
                }
            }
            std::printf("Rigid pose round %u, %u jobs in queue order\n",round,jobs);
        }
        return true;
    }

    bool rigidWrites(PxPhysics& sdk,PxVulkanContext& ctx)
    {
        for(PxU32 i=0;i<2;++i)
        {
            auto* body=bodies[i]=sdk.createRigidDynamic(PxTransform(8.f+float(i),0,0));
            if(!body || !scene->addActor(*body)) return false;
        }
        auto step=[&]() { return scene->simulate(1.f/64.f) && scene->fetchResults(true); };
        if(!step()) return false;
        auto* it=static_cast<PxU32*>(host.mapped);
        auto* data=static_cast<PxU32*>(src.mapped);
        for(PxU32 round=0;round<3;++round)
        {
            it[0]=it[2]=bodies[0]->getGPUIndex();
            it[1]=bodies[1]->getGPUIndex();
            it[3]=PX_MAX_U32;
            std::memset(data,0,4*words*jobs);
            for(PxU32 j=0;j<jobs;++j)
            {
                data[j*words]=PX_MAX_U32;
                if(j==1 || j==5 || j==7) continue;
                for(PxU32 k=0;k<6;++k)
                {
                    const float value=float(1+10*j+round+k);
                    std::memcpy(data+j*words+2+k,&value,4);
                }
            }
            data[3*words+7]=0x7fc00000u;
            auto batch=[&](bool delayed)
            {
                for(PxU32 j=0;j<jobs;++j)
                {
                    const auto q=request(j,true);
                    auto setup=[&](auto& r) {
                        r.indices=q.indices;
                        r.indexBytes=q.indexBytes;
                        r.count=2;
                        r.data=q.data;
                        r.dataBytes=q.dataBytes;
                        r.statusOffset=q.statusOffset;
                        r.wait=delayed?VK_NULL_HANDLE:q.wait;
                        r.signal=q.signal;
                    };
                    if(j==1 || j==5 || j==7)
                    {
                        PxVulkanRigidRead r;
                        setup(r);
                        r.offsets[1]=q.dataOffset;
                        r.offsets[2]=q.dataOffset+24;
                        if(!PxGetVulkanRigidDynamicData(*scene,ctx,r)) return false;
                        continue;
                    }
                    if(j==6) bodies[0]->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
                    PxVulkanRigidWrite w;
                    setup(w);
                    w.offsets[j==6?2:1]=q.dataOffset;
                    if(j==2) w.count=3;
                    if(j==4) w.indexOffset=8;
                    if(!j)
                    {
                        auto bad=w;
                        bad.signal=VK_NULL_HANDLE;
                        if(PxSubmitVulkanRigidDynamicWrite(*scene,ctx,bad)) return false;
                        bad=w;
                        bad.offsets[0]=q.dataOffset+4;
                        if(PxSubmitVulkanRigidDynamicWrite(*scene,ctx,bad)) return false;
                        bad=w;
                        bad.statusOffset=q.dataOffset;
                        if(PxSubmitVulkanRigidDynamicWrite(*scene,ctx,bad)) return false;
                    }
                    if(!PxSubmitVulkanRigidDynamicWrite(*scene,ctx,w)) return false;
                }
                return true;
            };
            if(!submitBatch(ctx,round!=1,round+1,batch,round==2)) return false;
            const PxU32 status[]={0,0,1u<<25,1u<<26,1u<<24,0,0,0};
            for(PxU32 j=0;j<jobs;++j) if(data[j*words]!=status[j]) return false;
            // Earlier reads must retain both velocities despite the later
            // role change. Rejected batches cannot patch even one actor.
            if(std::memcmp(data+2,data+words+2,24) ||
               std::memcmp(data+words+2,data+5*words+2,48) ||
               std::memcmp(data+6*words+2,data+7*words+8,24) ||
               std::memcmp(data+5,data+7*words+5,12)) return false;
            for(PxU32 k=0;k<3;++k) if(data[7*words+2+k]) return false;
            if(round!=2)
            {
                bodies[0]->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,false);
                bodies[0]->wakeUp();
                if(!step()) return false;
            }
            std::printf("Rigid command round %u, %u jobs in queue order\n",round,jobs);
        }
        return true;
    }

    bool propagation(PxPhysics& sdk,PxVulkanContext& ctx,bool combined=false)
    {
        poseMaterial=sdk.createMaterial(0,0,0);
        if(!poseMaterial) return false;
        PxShape* tips[2]={};
        for(PxU32 i=0;i<2;++i)
        {
            PxArticulationLink* links[2]={};
            if(trees[i]->getLinks(links,2)!=2) return false;
            tips[i]=PxRigidActorExt::createExclusiveShape(*links[1],PxSphereGeometry(.125f),*poseMaterial);
            if(!tips[i]) return false;
        }
        auto update=request(0,true);
        update.type=Op::eUPDATE_KINEMATIC;
        auto reject=[&](){return !PxSubmitVulkanArticulationData(*scene,ctx,update);};
        if(!reject() || !scene->simulate(1.f/64.f) || !scene->fetchResults(true)) return false;
        PxU32 sentinel=123;
        update.completionStatus=&sentinel;
        if(!reject() || sentinel!=123) return false;
        update.completionStatus=nullptr;
        update.signal=update.wait;
        if(!reject()) return false;
        update.signal=VK_NULL_HANDLE;
        if(!reject()) return false;
        update.signal=chain[1];
        update.statusOffset=VK_WHOLE_SIZE;
        if(!reject()) return false;
        auto* data=static_cast<PxU32*>(src.mapped);
        PxVulkanArticulationRead initial;
        initial.type=PxArticulationGPUAPIReadType::eLINK_GLOBAL_POSE;
        initial.indices=host.buffer;
        initial.indexBytes=8;
        initial.count=2;
        initial.data=src.buffer;
        initial.dataBytes=4*words;
        if(!PxGetVulkanArticulationData(*scene,ctx,initial)) return false;
        auto start=[&](PxU32 n){ float x; std::memcpy(&x,data+n,4); return x; };
        float oldFixed=start(12),oldFree=start(26)-start(19);
        for(PxU32 round=0;round<4;++round)
        {
            std::memset(data,0xcd,4*words*jobs);
            const float fixed=.125f+.25f*round,free=.25f+.25f*round;
            const bool poisoned=round==1;
            const float replacement=-fixed,finalPosition=poisoned?fixed:replacement;
            std::memcpy(data+2,&fixed,4);
            std::memcpy(data+3,&free,4);
            std::memcpy(data+5*words+2,&replacement,4);
            if(poisoned) data[5*words+3]=0x7fc00000u;
            const PxU32 total=2+cols*cols+2*cols+2;
            if(combined) data[words+total]=0x7fc00000u;
            if(!submitBatch(ctx,round!=1,round+1,[&](bool delayed) {
                for(PxU32 j=0;j<jobs;++j)
                {
                    auto q=request(j,true);
                    q.type=Op::eUPDATE_KINEMATIC;
                    q.count=2;
                    q.indexOffset=0;
                    if(delayed) q.wait=VK_NULL_HANDLE;
                    if(j==0 || j==5)
                    {
                        PxVulkanArticulationWrite w;
                        w.type=PxArticulationGPUAPIWriteType::eJOINT_POSITION;
                        w.indices=q.indices;
                        w.indexBytes=q.indexBytes;
                        w.count=j==5 && !poisoned?1:2;
                        w.data=q.data;
                        w.dataBytes=q.dataBytes;
                        w.dataOffset=q.dataOffset;
                        w.statusOffset=q.statusOffset;
                        w.wait=q.wait;
                        w.signal=q.signal;
                        if(!PxSubmitVulkanArticulationWrite(*scene,ctx,w)) return false;
                    }
                    else if(j==2 || j==4 || j==7)
                    {
                        PxVulkanArticulationRead r;
                        r.type=PxArticulationGPUAPIReadType::eLINK_GLOBAL_POSE;
                        r.indices=q.indices;
                        r.indexBytes=q.indexBytes;
                        r.count=2;
                        r.data=q.data;
                        r.dataBytes=q.dataBytes;
                        r.dataOffset=q.dataOffset;
                        r.statusOffset=q.statusOffset;
                        r.wait=q.wait;
                        r.signal=q.signal;
                        if(!PxGetVulkanArticulationData(*scene,ctx,r)) return false;
                    }
                    else
                    {
                        if(j==1) { q.count=3; q.indexOffset=poisoned?4:0; }
                        if(j==3) { q.count=1; q.indexOffset=4; }
                        if(combined)
                        {
                            // Invalid centroidal input after successful tree
                            // selection must roll back implicit propagation.
                            q.type=j==1?Op::eCENTROIDAL_MOMENTUM_MATRICES:j==3?
                                Op::eARTICULATION_COMS_WORLD_FRAME:Op::eMASS_MATRICES;
                            if(j==6) q.count=3;
                            if(!PxSubmitVulkanArticulationUpdateAndCompute(*scene,ctx,q)) return false;
                        }
                        else if(!PxSubmitVulkanArticulationData(*scene,ctx,q)) return false;
                    }
                }
                if(!round) tips[0]->setLocalPose(PxTransform(0,.125f,0));
                if(round==2)
                {
                    const PxU32 id=trees[1]->getGPUIndex();
                    scene->removeArticulation(*trees[1]);
                    if(!scene->addArticulation(*trees[1]) || trees[1]->getGPUIndex()!=id) return false;
                }
                return true;
            },round==3)) return false;
            for(PxU32 j=0;j<jobs;++j)
            {
                const PxU32 error=j==1?(poisoned?1u<<24:combined?1u<<26:1u<<25):j==5 && poisoned?1u<<26:0;
                const auto* row=data+j*words;
                if(row[0]!=error || row[1]!=0xcdcdcdcdu) return false;
                auto get=[&](PxU32 n) { float x; std::memcpy(&x,row+2+n,4); return x; };
                if(combined && j==1)
                    for(PxU32 k=2;k<words;++k) if(row[k]!=(k==total?0x7fc00000u:0xcdcdcdcdu)) return false;
                if(combined && j==3 && (get(0)!=4.5f || get(1)!=start(4*words+21)+.5f*free || get(2)!=0))
                    return false;
                if(combined && j==6 && (get(0)!=2 || get(cols*cols)!=4 || get(2*cols*cols)!=2)) return false;
                if(j!=2 && j!=4 && j!=7) continue;
                // Duplicate/absent selection must not publish either tree.
                // The next command propagates only the floating tree, the
                // final one consumes the last successful fixed-base write.
                if(get(12)!=(j==7?finalPosition:oldFixed)) return false;
                if(get(26)-get(19)!=(j==2?oldFree:free)) return false;
            }
            oldFixed=finalPosition;
            oldFree=free;
            if(round==2)
            {
                // The already issued reads still saw the old owner. A new
                // selection cannot address its replacement until upload.
                auto check=request(0,false);
                check.type=Op::eUPDATE_KINEMATIC;
                check.count=2;
                check.signal=chain[0];
                initial.wait=chain[0];
                initial.dataOffset=8;
                if(!PxSubmitVulkanArticulationData(*scene,ctx,check) ||
                   !PxGetVulkanArticulationData(*scene,ctx,initial) || data[0]!=(1u<<24) ||
                   start(14)!=oldFixed || start(28)-start(21)!=0) return false;
                initial.wait=VK_NULL_HANDLE;
                initial.dataOffset=0;
                if(!scene->simulate(1.f/64.f) || !scene->fetchResults(true) ||
                   !PxGetVulkanArticulationData(*scene,ctx,initial)) return false;
                oldFixed=start(12);
                oldFree=start(26)-start(19);
                if(oldFree!=0) return false;
            }
            std::printf("Resident %s round %u passed with ordered writes and atomic validation\n",
                        combined?"compute":"propagation",round);
        }
        return true;
    }

    bool coriolis(PxVulkanContext& ctx)
    {
        using Write=PxArticulationGPUAPIWriteType;
        auto* data=static_cast<PxU32*>(src.mapped);
        auto bias=[&](PxU32 job) {
            auto r=request(job,true);
            r.type=Op::eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION;
            return r;
        };
        auto put=[&](Write::Enum type,PxVec3 value) {
            PxVulkanArticulationWrite w;
            w.type=type;
            w.count=1;
            w.indices=host.buffer;
            w.indexBytes=8;
            w.indexOffset=4;
            w.data=src.buffer;
            w.dataBytes=12;
            std::memcpy(data,&value,12);
            return PxSetVulkanArticulationData(*scene,ctx,w);
        };
        const auto step=[&](){return scene->simulate(1.f/64.f) && scene->fetchResults(true);};
        if(!step()) return false;
        const PxU32 id=trees[1]->getGPUIndex();
        scene->removeArticulation(*trees[1]);
        if(!scene->addArticulation(*trees[1]) || trees[1]->getGPUIndex()!=id ||
           PxSubmitVulkanArticulationData(*scene,ctx,bias(0)) || !step()) return false;
        for(PxU32 round=0;round<3;++round)
        {
            if(!put(Write::eROOT_LINEAR_VELOCITY,PxVec3(0)) || !put(Write::eROOT_ANGULAR_VELOCITY,PxVec3(0,0,1)) ||
               !put(Write::eJOINT_VELOCITY,PxVec3(2,0,0)) || PxSubmitVulkanArticulationData(*scene,ctx,bias(0)))
                return false;
            auto sync=request(0,false);
            sync.count=1;
            sync.indexOffset=4;
            sync.type=Op::eUPDATE_KINEMATIC;
            if(!PxComputeVulkanArticulationData(*scene,ctx,sync)) return false;
            std::memset(data,0xcd,4*words*jobs);
            if(!submitBatch(ctx,round!=1,round+1,[&](bool delayed) {
                for(PxU32 j=0;j<jobs;++j)
                {
                    auto q=bias(j);
                    if(delayed) q.wait=VK_NULL_HANDLE;
                    if(j==1 || j==3)
                    {
                        PxVulkanArticulationRead r;
                        r.type=PxArticulationGPUAPIReadType::eLINK_ANGULAR_VELOCITY;
                        r.indices=q.indices;
                        r.indexBytes=q.indexBytes;
                        r.indexOffset=4;
                        r.count=1;
                        r.data=q.data;
                        r.dataBytes=q.dataBytes;
                        r.dataOffset=q.dataOffset;
                        r.statusOffset=q.statusOffset;
                        r.wait=q.wait;
                        r.signal=q.signal;
                        if(!PxGetVulkanArticulationData(*scene,ctx,r)) return false;
                    }
                    else
                    {
                        if(!j) q.indexOffset=4;
                        if(!PxSubmitVulkanArticulationData(*scene,ctx,q)) return false;
                    }
                }
                return true;
            },round==2)) return false;
            for(PxU32 j=0;j<jobs;++j)
            {
                const bool invalid=j==0 || j==jobs-1;
                const auto* row=data+j*words;
                if(row[0]!=(invalid?1u<<24:0) || row[1]!=0xcdcdcdcdu) return false;
                if(invalid)
                {
                    for(PxU32 i=2;i<words;++i) if(row[i]!=0xcdcdcdcdu) return false;
                    continue;
                }
                auto get=[&](PxU32 n) { float x; std::memcpy(&x,row+2+n,4); return x; };
                // The revolute tip starts at wx=2. Only a successful
                // compensation clamps it to .75. The root spins about Z
                // at 1 rad/s with a mass of 2 at X=1 and unit tip inertia.
                if(j==1 || j==3)
                {
                    if(get(3)!=(j==1?2.f:.75f)) return false;
                }
                else if(get(cols)!=-2.f || get(cols+4)!=.75f || get(0)!=0.f || get(2*cols)!=0.f) return false;
            }
            std::printf("Resident Coriolis round %u passed with validation and velocity publication\n",round);
        }
        return true;
    }

    bool writes(PxVulkanContext& ctx)
    {
        using Write=PxArticulationGPUAPIWriteType;
        auto write=[&](PxU32 j,bool delayed) {
            auto q=request(j,true);
            PxVulkanArticulationWrite w;
            w.type=Write::eJOINT_FORCE;
            w.indices=q.indices;
            w.indexBytes=q.indexBytes;
            w.data=q.data;
            w.dataBytes=q.dataBytes;
            w.dataOffset=q.dataOffset;
            w.statusOffset=q.statusOffset;
            w.count=2;
            w.wait=delayed?VK_NULL_HANDLE:q.wait;
            w.signal=q.signal;
            return w;
        };
        auto submit=[&](const PxVulkanArticulationWrite& w) {
            return PxSubmitVulkanArticulationWrite(*scene,ctx,w);
        };
        auto step=[&]() {return scene->simulate(1.f/64.f) && scene->fetchResults(true);};
        if(submit(write(0,true)) || !step() || !overwrite(ctx,true)) return false;
        auto* data=static_cast<PxU32*>(src.mapped);
        auto put=[&](PxU32 j,PxU32 k,float value){std::memcpy(data+words*j+2+k,&value,4);};
        auto get=[&](PxU32 j,PxU32 k) {
            float v;
            std::memcpy(&v,data+words*j+2+k,4);
            return v;
        };
        // The first two commands modify the same joint. An invalid final
        // command must preserve both trees. Until propagation, only the
        // root and joint channels see these changes.
        const Write::Enum edits[]={Write::eJOINT_POSITION,Write::eJOINT_POSITION,Write::eJOINT_VELOCITY,
            Write::eROOT_GLOBAL_POSE,Write::eROOT_LINEAR_VELOCITY,Write::eROOT_ANGULAR_VELOCITY,
            Write::eJOINT_VELOCITY,Write::eJOINT_POSITION};
        static_assert(PX_ARRAY_SIZE(edits)==jobs,"one command per range");
        std::memset(data,0,4*words*jobs);
        put(0,0,1.f); put(0,1,2.f);
        put(1,0,.375f); put(1,1,-.25f);
        put(2,0,1.f); put(2,1,2.f);
        const PxTransform poses[]={PxTransform(PxIdentity),PxTransform(4.5f,.5f,0)};
        std::memcpy(data+3*words+2,poses,sizeof(poses));
        put(4,3,.5f);
        put(5,5,1.f);
        put(6,0,8.f);
        put(7,0,8.f);
        data[7*words+3]=0x7fc00000u;
        if(!submitBatch(ctx,true,1,[&](bool delayed) {
            for(PxU32 j=0;j<jobs;++j)
            {
                auto w=write(j,delayed);
                w.type=edits[j];
                if(j==6) w.count=3;
                if(!submit(w)) return false;
            }
            // A dependent read-only compute must decline without waiting.
            return !PxSubmitVulkanArticulationData(*scene,ctx,request(0,true));
        })) return false;
        for(PxU32 j=0;j<jobs;++j)
            if(data[j*words]!=(j==6?1u<<25:j==7?1u<<26:0)) return false;
        using Read=PxArticulationGPUAPIReadType;
        auto read=[&](Read::Enum type) {
            PxVulkanArticulationRead r;
            r.type=type;
            r.indices=host.buffer;
            r.indexBytes=8;
            r.count=2;
            r.data=src.buffer;
            r.dataBytes=4*words;
            r.dataOffset=8;
            return PxGetVulkanArticulationData(*scene,ctx,r);
        };
        if(!read(Read::eJOINT_POSITION) || get(0,0)!=.375f || get(0,1)!=-.25f ||
           !read(Read::eJOINT_VELOCITY) || get(0,0)!=1.f || get(0,1)!=2.f ||
           !read(Read::eLINK_GLOBAL_POSE) || get(0,12)==.375f || get(0,19)!=.5f || get(0,26)==.25f) return false;
        auto update=request(0,false);
        update.type=Op::eUPDATE_KINEMATIC;
        update.count=1;
        if(!PxComputeVulkanArticulationData(*scene,ctx,update) ||
           !read(Read::eLINK_GLOBAL_POSE) || get(0,12)!=.375f || get(0,26)==.25f ||
           PxSubmitVulkanArticulationData(*scene,ctx,request(0,true))) return false;
        update.indexOffset=4;
        if(!PxComputeVulkanArticulationData(*scene,ctx,update) ||
           !read(Read::eLINK_GLOBAL_POSE) || get(0,25)!=5.5f || get(0,26)!=.25f ||
           !read(Read::eLINK_LINEAR_VELOCITY) || get(0,4)!=1.f || get(0,9)!=.75f || get(0,10)!=3.f) return false;
        std::puts("Articulation edit commands and independent propagation passed");
        for(PxU32 round=0;round<3;++round)
        {
            // Reuse an ID before simulation initializes its new device row.
            const bool hole=round==1;
            if(hole)
            {
                // Consume the GPU signal via a read, but retire the SDK
                // command slot only after the owner has been replaced.
                auto prior=write(0,true);
                prior.type=Write::eJOINT_POSITION;
                prior.indices=host.buffer;
                prior.indexOffset=4;
                prior.count=1;
                prior.data=src.buffer;
                prior.signal=chain[0];
                put(0,0,8.f);
                if(!submit(prior)) return false;
                PxVulkanArticulationRead verify;
                verify.type=Read::eJOINT_POSITION;
                verify.indices=host.buffer;
                verify.indexOffset=4;
                verify.indexBytes=8;
                verify.count=1;
                verify.data=src.buffer;
                verify.dataBytes=4*words;
                verify.dataOffset=16;
                verify.wait=chain[0];
                if(!PxGetVulkanArticulationData(*scene,ctx,verify) || get(0,2)!=8.f) return false;
                const auto id=trees[1]->getGPUIndex();
                scene->removeArticulation(*trees[1]);
                if(!scene->addArticulation(*trees[1]) || trees[1]->getGPUIndex()!=id) return false;
            }
            const float force=4.f+round;
            std::memset(data,0xcd,4*words*jobs);
            for(PxU32 j=0;j<jobs;++j)
            {
                put(j,0,j==0?force:50.f+round);
                put(j,1,j==0?-force:51.f);
                put(j,2,52.f);
            }
            data[4*words+3]=0x7fc00000u;
            if(!submitBatch(ctx,round!=1,round+2,[&](bool delayed) {
                auto w=write(0,delayed);
                PxU32 untouched=123;
                w=write(0,delayed); w.completionStatus=&untouched;
                if(submit(w) || untouched!=123) return false;
                w=write(0,delayed); w.signal=VK_NULL_HANDLE;
                if(submit(w)) return false;
                w=write(0,delayed); w.statusOffset=VK_WHOLE_SIZE;
                if(submit(w)) return false;
                w=write(0,delayed); w.statusOffset=w.dataOffset;
                if(submit(w)) return false;
                w=write(0,delayed); w.wait=w.signal;
                if(submit(w)) return false;
                for(PxU32 j=0;j<jobs;++j)
                {
                    w=write(j,delayed);
                    if(j==1 || j==6)
                    {
                        PxVulkanArticulationRead r;
                        r.type=PxArticulationGPUAPIReadType::eJOINT_FORCE;
                        r.count=2;
                        r.indices=w.indices;
                        r.indexBytes=w.indexBytes;
                        r.data=w.data;
                        r.dataBytes=w.dataBytes;
                        r.dataOffset=w.dataOffset;
                        r.statusOffset=w.statusOffset;
                        r.wait=w.wait;
                        r.signal=w.signal;
                        if(!PxGetVulkanArticulationData(*scene,ctx,r)) return false;
                    }
                    else if(j==5)
                    {
                        auto r=request(j,true);
                        r.type=Op::eMASS_MATRICES;
                        r.count=1;
                        r.wait=w.wait;
                        if(!PxSubmitVulkanArticulationData(*scene,ctx,r)) return false;
                    }
                    else
                    {
                        if(j==0 && hole) w.count=1;
                        if(j==2) w.count=3;
                        if(j==3) { w.count=2; w.indexOffset=8; }
                        if(j==7) w.type=round==2?Write::eJOINT_POSITION:Write::eJOINT_TARGET_VELOCITY;
                        if(!submit(w)) return false;
                    }
                }
                return true;
            },round==2)) return false;
            const PxU32 absent=hole?1u<<24:0;
            const PxU32 status[]={0,0,(1u<<25)|absent,1u<<24,hole?absent:1u<<26,0,0,absent};
            for(PxU32 j=0;j<jobs;++j)
                if(data[words*j]!=status[j] || data[words*j+1]!=0xcdcdcdcdu) return false;
            if(get(1,0)!=force || get(1,1)!=(hole?0:-force) || get(5,0)!=2 ||
               get(6,0)!=force || get(6,1)!=(hole?0:-force)) return false;
            std::printf("Articulation command round %u, %u jobs in queue order\n",round,jobs);
            if(round==2) break;
            PxVulkanArticulationRead r;
            r.type=PxArticulationGPUAPIReadType::eJOINT_TARGET_VELOCITY;
            r.count=1;
            r.indices=host.buffer;
            r.indexBytes=4;
            r.data=src.buffer;
            r.dataBytes=16;
            r.dataOffset=8;
            // A mixed command with a newly inserted tree cannot change
            // even the previously published tree's drive target.
            if(!PxGetVulkanArticulationData(*scene,ctx,r) || get(0,0)!=50.f) return false;
            if(!step()) return false;
        }
        return !scene;
    }

    bool overwrite(PxVulkanContext& ctx,bool direct)
    {
        // A synchronous edit queued after an asynchronous one must win
        // without a caller-side wait between the two. Keep their inputs
        // disjoint and consume the binary signal after reading the result.
        PxVulkanArticulationWrite w;
        w.type=PxArticulationGPUAPIWriteType::eJOINT_POSITION;
        w.indices=host.buffer;
        w.indexBytes=4;
        w.count=1;
        w.data=src.buffer;
        w.dataBytes=32;
        w.statusOffset=0;
        w.dataOffset=4;
        w.signal=chain[0];
        const float input[]={-1,8,-1,9};
        std::memcpy(src.mapped,input,sizeof(input));
        if(!direct) return !PxSubmitVulkanArticulationWrite(*scene,ctx,w);
        if(!PxSubmitVulkanArticulationWrite(*scene,ctx,w)) return false;
        w.signal=VK_NULL_HANDLE;
        w.statusOffset=8;
        w.dataOffset=12;
        if(!PxSetVulkanArticulationData(*scene,ctx,w)) return false;
        PxVulkanArticulationRead r;
        r.type=PxArticulationGPUAPIReadType::eJOINT_POSITION;
        r.indices=w.indices;
        r.indexBytes=w.indexBytes;
        r.count=1;
        r.data=w.data;
        r.dataBytes=w.dataBytes;
        r.dataOffset=16;
        r.wait=chain[0];
        if(!PxGetVulkanArticulationData(*scene,ctx,r)) return false;
        const float expected[]={0,8,0,9,9};
        return !std::memcmp(src.mapped,expected,sizeof(expected));
    }

    template<class Batch>
    bool submitBatch(PxVulkanContext& ctx,bool hold,uint64_t target,Batch batch,bool releaseScene=false)
    {
        // Hold the application's producer on a host timeline. The watchdog
        // releases the queue if a regression blocks inside submission.
        if(vkResetFences(device,1,&end)!=VK_SUCCESS) return false;
        VkSubmitInfo info={};
        info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount=1;
        info.pCommandBuffers=&producer;
        info.signalSemaphoreCount=1;
        info.pSignalSemaphores=chain;
        const bool delayed=gate && hold;
        const uint64_t unused=0;
        VkPipelineStageFlags stage=VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkTimelineSemaphoreSubmitInfo timeline={};
        if(delayed)
        {
            timeline.sType=VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
            timeline.waitSemaphoreValueCount=timeline.signalSemaphoreValueCount=1;
            timeline.pWaitSemaphoreValues=&target;
            timeline.pSignalSemaphoreValues=&unused;
            info.pNext=&timeline;
            info.waitSemaphoreCount=1;
            info.pWaitSemaphores=&gate;
            info.pWaitDstStageMask=&stage;
        }
        if(PxSubmitVulkan(ctx,info)!=VK_SUCCESS) return false;
        std::mutex lock;
        std::condition_variable wake;
        bool done=false,early=false;
        std::thread watchdog([&]{
            if(!delayed) return;
            std::unique_lock<std::mutex> held(lock);
            early=!wake.wait_for(held,std::chrono::seconds(15),[&]{return done;});
            VkSemaphoreSignalInfo signal={};
            signal.sType=VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
            signal.semaphore=gate;
            signal.value=target;
            if(vkSignalSemaphore(device,&signal)!=VK_SUCCESS) early=true;
        });
        const bool ok=batch(delayed);
        {
            std::lock_guard<std::mutex> held(lock);
            done=true;
        }
        wake.notify_one();
        watchdog.join();
        if(!ok || early) return false;
        if(releaseScene) PX_RELEASE(scene);
        VkPipelineStageFlags waits[jobs+1];
        for(auto& mask:waits) mask=stage;
        info.signalSemaphoreCount=0;
        info.pNext=nullptr;
        info.waitSemaphoreCount=delayed?jobs+1:1;
        info.pWaitSemaphores=delayed?chain:chain+jobs;
        info.pWaitDstStageMask=waits;
        info.pCommandBuffers=&consumer;
        if(PxSubmitVulkan(ctx,info,end)!=VK_SUCCESS ||
           vkWaitForFences(device,1,&end,VK_TRUE,10000000000ull)!=VK_SUCCESS) return false;
        if(delayed) std::puts("All submissions returned before the producer was released");
        return true;
    }
};
}

int main(int argc,char** argv)
{
    if(!regressionDevice::parse(argc,argv,1)) return 1;
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* base=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!base) return 1;
    regressionDevice::config.enableValidation=true;
    auto* ctx=PxCreateVulkanContext(*base,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*base,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    bool ok=false;
    if(ctx && sdk && cpu)
    {
        Fixture test;
        ok=test.setup(*sdk,*cpu,*ctx) && test.overwrite(*ctx,false) && test.verify(*ctx,false) && test.verify(*ctx,true) && test.rigid(*sdk,*ctx) && test.reports(*sdk,*ctx) &&
           test.linkReads(*ctx) && test.sdfReads(*sdk,*ctx);
        Fixture direct;
        ok=ok && direct.setup(*sdk,*cpu,*ctx,true) && direct.writes(*ctx);
        Fixture motion;
        ok=ok && motion.setup(*sdk,*cpu,*ctx,true) && motion.propagation(*sdk,*ctx);
        Fixture compute;
        ok=ok && compute.setup(*sdk,*cpu,*ctx,true) && compute.propagation(*sdk,*ctx,true);
        Fixture bias;
        ok=ok && bias.setup(*sdk,*cpu,*ctx,true,true) && bias.coriolis(*ctx);
        Fixture rigid;
        ok=ok && rigid.setup(*sdk,*cpu,*ctx,true) && rigid.rigidWrites(*sdk,*ctx);
        Fixture pose;
        ok=ok && pose.setup(*sdk,*cpu,*ctx,true) && pose.poseWrites(*sdk,*ctx);
    }
    PX_RELEASE(cpu);
    PX_RELEASE(sdk);
    PX_RELEASE(ctx);
    base->release();
    std::printf("Articulation submit %s\n",ok?"passed":"failed");
    return ok?0:1;
}
