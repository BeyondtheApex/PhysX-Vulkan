// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#include <limits>
#ifndef TEST_CUDA
#include "RegressionAllocation.h"
#endif

namespace {
constexpr PxU32 count=3;
struct Packet
{
    PxTransform pose[count];
    PxVec3 fields[4][count];
};
static_assert(sizeof(Packet)==count*19*4,"Rigid GPU API records");
struct Direct
{
#ifdef TEST_CUDA
    using C=Ext::PxCudaHelpersExt;
    Context* ctx=nullptr;
    PxU32* nodes=nullptr;
    Packet* device=nullptr;
    ~Direct()
    {
        if(nodes) C::freeDeviceBuffer(*ctx,nodes);
        if(device) C::freeDeviceBuffer(*ctx,device);
    }
#else
    RegressionAllocation nodes,data;
#ifdef TEST_RIGID_SUBMIT_WRITE
    VkDevice device=VK_NULL_HANDLE;
    VkSemaphore signal=VK_NULL_HANDLE;
    VkFence fence=VK_NULL_HANDLE;
    ~Direct()
    {
        if(signal) vkDestroySemaphore(device,signal,nullptr);
        if(fence) vkDestroyFence(device,fence,nullptr);
    }
    bool queued(PxScene& scene,Context& gpu,PxVulkanRigidWrite r,PxU32 expected,const Packet& p)
    {
        r.signal=signal;
        r.statusOffset=sizeof(Packet);
        r.dataBytes+=4;
        auto* status=static_cast<PxU32*>(data.mapped)+sizeof(Packet)/4;
        *status=PX_MAX_U32;
        if(!PxSubmitVulkanRigidDynamicWrite(scene,gpu,r)) return false;
        VkSubmitInfo info={};
        info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        const VkPipelineStageFlags stage=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        info.pWaitSemaphores=&signal;
        info.pWaitDstStageMask=&stage;
        info.waitSemaphoreCount=1;
        if(PxSubmitVulkan(gpu,info,fence)!=VK_SUCCESS ||
           vkWaitForFences(device,1,&fence,VK_TRUE,10000000000ull)!=VK_SUCCESS)
        {
            vkDeviceWaitIdle(device);
            return false;
        }
        return vkResetFences(device,1,&fence)==VK_SUCCESS && *status==expected &&
               !std::memcmp(data.mapped,&p,sizeof(Packet));
    }
#endif
#endif
    bool init(Context& gpu,PxU32* ids)
    {
#ifdef TEST_CUDA
        ctx=&gpu;
        nodes=C::allocDeviceBuffer<PxU32>(gpu,count);
        device=C::allocDeviceBuffer<Packet>(gpu,1);
        if(!nodes || !device) return false;
        C::copyHToD(gpu,nodes,ids,count);
        PxScopedCudaLock lock(gpu);
        return !gpu.getCudaContext()->streamSynchronize(nullptr);
#else
        auto d=PxGetVulkanDevice(gpu);
        size_t bytes=sizeof(Packet);
#ifdef TEST_RIGID_SUBMIT_WRITE
        device=d.device;
        VkSemaphoreCreateInfo si={};
        si.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkFenceCreateInfo fi={};
        fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if(vkCreateSemaphore(device,&si,nullptr,&signal)!=VK_SUCCESS ||
           vkCreateFence(device,&fi,nullptr,&fence)!=VK_SUCCESS) return false;
        bytes+=4;
#endif
        if(!nodes.init(d,count*4,true) || !data.init(d,bytes,true)) return false;
        std::memcpy(nodes.mapped,ids,count*4);
        return true;
#endif
    }
    bool refresh(Context& gpu,PxU32* ids)
    {
#ifdef TEST_CUDA
        C::copyHToD(gpu,nodes,ids,count);
        PxScopedCudaLock lock(gpu);
        return !gpu.getCudaContext()->streamSynchronize(nullptr);
#else
        PX_UNUSED(gpu);
        std::memcpy(nodes.mapped,ids,count*4);
        return true;
#endif
    }
#ifndef TEST_CUDA
    bool rollback(PxScene& scene,Context& gpu,const Packet& original,PxU32* ids)
    {
        auto* indices=static_cast<PxU32*>(nodes.mapped);
        for(PxU32 kind=0;kind<7;kind++)
        {
            Packet edits=original;
            for(PxU32 i=0;i<count;i++)
            {
                edits.pose[i].p.x+=8;
                edits.pose[i].q=PxQuat(0,0,1,0);
                edits.fields[0][i]=PxVec3(12);
                edits.fields[1][i]=PxVec3(-7);
            }
            if(kind==0) indices[2]=PX_MAX_U32;
            if(kind==1) indices[2]=indices[0];
            if(kind==2) edits.fields[1][2].z=std::numeric_limits<float>::quiet_NaN();
            if(kind==4 || kind==5)
            {
                edits.fields[kind-2][1]=PxVec3(12.f);
                edits.fields[kind-2][2].z=std::numeric_limits<float>::infinity();
            }
            const PxU32 masks[]={7,7,7,15,8,16,24},bits[]={24,25,26,28,26,26,28};
            if(!submit(scene,gpu,edits,masks[kind],1u<<bits[kind])) return false;
            if(!refresh(gpu,ids) || !submit(scene,gpu,edits,0) || std::memcmp(&edits,&original,sizeof(Packet))) return false;
        }
        return true;
    }
#endif
    bool submit(PxScene& scene,Context& gpu,Packet& p,PxU32 mask,PxU32 expected=0,bool newActor=false)
    {
#ifdef TEST_CUDA
        PX_UNUSED(expected);
        PX_UNUSED(newActor);
        auto& api=scene.getDirectGPUAPI();
        if(mask)
        {
            C::copyHToD(gpu,device,&p,1);
            PxScopedCudaLock lock(gpu);
            if(gpu.getCudaContext()->streamSynchronize(nullptr)) return false;
        }
        for(PxU32 i=0;i<5;i++)
        {
            void* field=i?static_cast<void*>(device->fields[i-1]):device->pose;
            if(!mask)
            {
                if(!api.getRigidDynamicData(field,nodes,PxRigidDynamicGPUAPIReadType::Enum(i),count)) return false;
            }
            else if((mask&(1u<<i)) &&
                    !api.setRigidDynamicData(field,nodes,PxRigidDynamicGPUAPIWriteType::Enum(i),count)) return false;
        }
        if(!mask)
        {
            C::copyDToH(gpu,&p,device,1);
            PxScopedCudaLock lock(gpu);
            if(gpu.getCudaContext()->streamSynchronize(nullptr)) return false;
        }
#else
        auto setup=[&](auto& request)
        {
            request.count=count;
            request.indices=nodes.buffer;
            request.indexBytes=count*4;
            request.data=data.buffer;
            request.dataBytes=sizeof(Packet);
            for(PxU32 i=0;i<5;i++) if(!mask || (mask&(1u<<i)))
                request.offsets[i]=i?sizeof(p.pose)+(i-1)*sizeof(p.fields[0]):0;
        };
        if(mask)
        {
            std::memcpy(data.mapped,&p,sizeof(p));
            PxVulkanRigidWrite r;
            setup(r);
#ifdef TEST_RIGID_SUBMIT_WRITE
            if(!(mask&1))
            {
                if(!newActor) return queued(scene,gpu,r,expected,p);
                if(!queued(scene,gpu,r,1u<<24,p)) return false;
            }
#else
            PX_UNUSED(newActor);
#endif
            PxU32 status=PX_MAX_U32;
            r.completionStatus=&status;
            if(PxSetVulkanRigidDynamicData(scene,gpu,r)!=(expected==0) || status!=expected) return false;
        }
        else
        {
            PxVulkanRigidRead r;
            setup(r);
            if(!PxGetVulkanRigidDynamicData(scene,gpu,r)) return false;
            std::memcpy(&p,data.mapped,sizeof(p));
        }
#endif
        return true;
    }
};

struct World
{
    PxScene* scene=nullptr;
    PxRigidDynamic* body[count]={};
    ~World() { for(auto*& b:body) PX_RELEASE(b); PX_RELEASE(scene); }
};
bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_BODY_ACCELERATIONS;
#ifdef TEST_CUDA
    // Direct GPU scenes unconditionally disable automatic sleeping.
    desc.flags|=PxSceneFlag::eDISABLE_SLEEPING;
#else
    if(mode&2) desc.flags|=PxSceneFlag::eDISABLE_SLEEPING;
#endif
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.gravity=PxVec3(0);
#if defined(TEST_CUDA) || defined(TEST_DEVICE_MOTION)
    desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
#endif
#ifdef TEST_CUDA
    desc.cudaContextManager=&gpu;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,gpu);
#endif
    if(!w.scene) return false;
    auto add=[&](PxU32 i)
    {
        auto* b=w.body[i]=sdk.createRigidDynamic(PxTransform(!(mode&128) && (mode&8) && i==1?.25f:float(i),0,0));
        auto* mat=sdk.createMaterial(.25f,.125f,0);
        auto* shape=b && mat?PxRigidActorExt::createExclusiveShape(*b,PxSphereGeometry(.125f),*mat):nullptr;
        PX_RELEASE(mat);
        if(!shape) return false;
        b->setLinearDamping(0);
        b->setAngularDamping(0);
        if(mode&128)
        {
            b->setMass(4);
            b->setMassSpaceInertiaTensor(PxVec3(2,4,8));
            if(mode&2) b->setRigidBodyFlag(PxRigidBodyFlag::eRETAIN_ACCELERATIONS,true);
        }
        if(i!=1) b->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        return w.scene->addActor(*b);
    };
    for(PxU32 i=0;i<count;i++) if(!add(i)) return false;
    auto step=[&]() { return w.scene->simulate(1.f/64.f) && w.scene->fetchResults(true); };
    if(!step()) return false;
    PxU32 ids[count]={w.body[2]->getGPUIndex(),w.body[1]->getGPUIndex(),w.body[0]->getGPUIndex()};
    Direct api;
    if(!api.init(gpu,ids)) return false;
#ifdef TEST_DEVICE_MOTION
    if(mode==0)
    {
        // The legacy API accepts CUDA pointers, never Vulkan handles.
        // Its metadata entry point is exercised in ArticulationResidentClient.
        struct Diagnostics final : PxErrorCallback
        {
            unsigned warnings=0,transfers=0,edits=0;
            void reportError(PxErrorCode::Enum code,const char* message,const char*,int) override
            {
                if(code==PxErrorCode::eDEBUG_WARNING && std::strstr(message,"PxGetVulkanRigidDynamicData")) ++warnings;
                if(code==PxErrorCode::eINVALID_OPERATION && std::strstr(message,"PxVulkanDirectGPUAPI.h")) ++transfers;
                if(code==PxErrorCode::eINVALID_OPERATION && std::strstr(message,"PxRigidDynamic::set")) ++edits;
            }
        } diagnostic;
        PxGetFoundation().registerErrorCallback(diagnostic);
        auto& body=*w.body[1];
        const bool zero=body.getLinearAcceleration().isZero() && body.getAngularAcceleration().isZero();
        body.setLinearVelocity(PxVec3(5));
        body.setGlobalPose(PxTransform(2,3,4));
        const bool rejected=!w.scene->getDirectGPUAPI().getRigidDynamicData(nullptr,nullptr,
            PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE,1);
        PxGetFoundation().deregisterErrorCallback(diagnostic);
        if(!zero || !rejected || diagnostic.warnings!=1 || diagnostic.transfers!=1 || diagnostic.edits!=2 ||
           !(w.scene->getFlags()&PxSceneFlag::eDISABLE_SLEEPING)) return false;
        std::puts("Direct ownership: warm-up, disabled sleep, SDK edits, CUDA transfer and acceleration warning passed");
    }
#endif
    for(PxU32 frame=0;frame<(mode&128?16u:10u);frame++)
    {
        Packet p={};
        if(mode&128)
        {
            const bool activate=frame==2 || frame==8 || frame==14;
            const bool deactivate=frame==5 || frame==10;
            if(activate || deactivate)
            {
                w.body[2]->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,deactivate);
                if(activate) w.body[2]->wakeUp();
            }
            const bool edit=frame==0 || frame==3 || frame==7 || frame==11;
            if(edit && (mode&4096))
            {
                auto& target=*w.body[1];
                if(mode&8192)
                    target.setCMassLocalPose(PxTransform(PxVec3(0,.0625f,0),PxQuat(.5f,-.5f,.5f,.5f)));
                const PxQuat q=frame==0 || frame==7?PxQuat(.5f,.5f,.5f,.5f):PxQuat(PxIdentity);
                target.setCMassLocalPose(PxTransform(PxVec3(.125f,0,0),q));
            }
            if((mode&1024) && (frame==3 || frame==7))
            {
                // A second edit before the next simulation must still
                // reference the same device mass and inertia.
                w.body[1]->setMass(32.f);
                w.body[1]->setMassSpaceInertiaTensor(PxVec3(16.f));
                w.body[1]->setMass(8.f);
                w.body[1]->setMassSpaceInertiaTensor(PxVec3(4.f));
                w.body[2]->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,frame==3);
                w.body[2]->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,frame!=3);
                if(frame==3) w.body[2]->wakeUp();
            }
            if((mode&1024) && frame==9)
            {
                // With a step between deletion and insertion the ID is
                // eligible for reuse. Also test an immediate replacement.
                if(!(mode&2048)) w.body[1]->setMass(64.f);
                w.scene->removeActor(*w.body[1]);
                PX_RELEASE(w.body[1]);
#ifndef TEST_KINEMATIC_DIRTY_REMOVE
                if(!(mode&2048) && !step()) return false;
#endif
                if(!add(1)) return false;
            }
            if(edit && (mode&512))
            {
                w.body[1]->setMass(frame==0?8.f:frame==3?2.f:16.f);
                w.body[1]->setMassSpaceInertiaTensor(PxVec3(frame==0?8.f:frame==3?2.f:4.f));
            }
            if(edit || ((mode&256) && (activate || deactivate)))
            {
                for(PxU32 i=0;i<count;i++)
                {
                    const float s=float(i+1);
                    p.pose[i]=PxTransform(PxVec3(float(2-i),0,.125f*s),PxQuat(.5f,.5f,.5f,.5f));
                    p.fields[2][i]=PxVec3(1,2,-4)*s;
                    p.fields[3][i]=PxVec3(2,1,-4)*s;
                }
                if((mode&8192) && (frame==0 || frame==11))
                {
                    Packet first=p;
                    first.pose[1].q=PxQuat(.5f,.5f,-.5f,.5f);
                    if(!api.submit(*w.scene,gpu,first,1)) return false;
                }
                if((mode&16384) && frame==7)
                {
                    // A pose between two mass edits supersedes the cached
                    // actor rotation without changing the uploaded local COM.
                    if(!api.submit(*w.scene,gpu,p,1)) return false;
                    w.body[1]->setCMassLocalPose(PxTransform(PxVec3(.125f,0,0),PxQuat(.5f,-.5f,.5f,.5f)));
                }
                if((frame==0 || frame==11) && !api.submit(*w.scene,gpu,p,1)) return false;
#ifndef TEST_CUDA
                if(mode&4096)
                {
                    Packet prior={};
                    if(!api.submit(*w.scene,gpu,prior,0) || !api.rollback(*w.scene,gpu,prior,ids)) return false;
                }
#endif
                if((mode&4) && !api.submit(*w.scene,gpu,p,8)) return false;
                if((mode&8) && !api.submit(*w.scene,gpu,p,16)) return false;
            }
            if(!edit && !step()) return false;
        }
        else if(frame==0 || frame==2 || frame==4)
        {
            for(PxU32 i=0;i<count;i++)
            {
                p.pose[i]=PxTransform(float(2-i),0,.125f);
                p.fields[0][i]=PxVec3(float(i+1),-.5f,float(frame));
                p.fields[1][i]=PxVec3(0,float(frame+1)*.125f,0);
                p.fields[2][i]=PxVec3(3,4,5);
                p.fields[3][i]=PxVec3(.125f,0,.25f);
            }
            const PxU32 mask=frame==0?2:frame==2?4:7;
            if(!api.submit(*w.scene,gpu,p,mask)) return false;
        }
        else
        {
            if((mode&4) && frame==3) w.body[2]->setKinematicTarget(PxTransform(2.f,.25f,0));
            if(frame==7)
            {
                w.body[2]->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,false);
                if(mode&16) w.body[2]->wakeUp();
                if(mode&96)
                {
                    for(PxU32 i=0;i<count;i++)
                    {
                        p.fields[0][i]=PxVec3(0,2,0);
                        p.fields[1][i]=PxVec3(1,0,0);
                    }
                    if(!api.submit(*w.scene,gpu,p,mode&32?2:4)) return false;
                }
            }
            if(frame==8) w.body[2]->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
            if(frame==9)
            {
                w.scene->removeActor(*w.body[0]);
#ifdef TEST_KINEMATIC_REBIND
                if(!w.scene->addActor(*w.body[0])) return false;
#else
                PX_RELEASE(w.body[0]);
                if(!add(0)) return false;
#endif
            }
            if(!step()) return false;
#ifndef TEST_CUDA
            if(frame==7 && w.body[2]->isSleeping() &&
               (!w.body[2]->getLinearVelocity().isZero() || !w.body[2]->getAngularVelocity().isZero())) return false;
#endif
        }
        if(frame>=7)
        {
            for(PxU32 i=0;i<count;i++) ids[i]=w.body[count-1-i]->getGPUIndex();
            if(!api.refresh(gpu,ids)) return false;
        }
        if(!api.submit(*w.scene,gpu,p,0)) return false;
#ifndef TEST_CUDA
        if(frame==4 && !api.rollback(*w.scene,gpu,p,ids)) return false;
#endif
        for(PxU32 i=0;i<count;i++)
        {
            const auto& x=p.pose[i];
            const PxVec4 values[]={PxVec4(x.p,0),PxVec4(x.q.x,x.q.y,x.q.z,x.q.w),PxVec4(p.fields[0][i],0),
                PxVec4(p.fields[1][i],0),PxVec4(p.fields[2][i],0),PxVec4(p.fields[3][i],0)};
            if(!trace.compare(values,6,frame,"rigid")) return false;
        }
    }
#ifndef TEST_CUDA
#ifndef TEST_DEVICE_MOTION
    // Native scenes also publish SDK kinematic targets. A queued target
    // must leave the last completed Direct velocities visible until the
    // step. Newer writes to either field still take precedence.
    if(mode<=1)
    {
        w.body[1]->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        auto& scene=*w.scene;
        for(PxU32 replace:{0u,2u,4u})
        {
            Packet p={};
            for(PxU32 i=0;i<count;++i)
            {
                p.pose[i]=PxTransform(float(2-i),0,0);
                p.fields[0][i]=PxVec3(5,0,0);
                p.fields[1][i]=PxVec3(0,0,3);
            }
            if(!api.submit(scene,gpu,p,7)) return false;
            auto& body=*w.body[2];
            body.setKinematicTarget(PxTransform(2.015625f,0,0));
            body.setKinematicTarget(PxTransform(2.03125f,0,0));
            auto check=[&](float x,float linear,float angular)
            {
                return api.submit(scene,gpu,p,0) && p.pose[0].p==PxVec3(x,0,0) &&
                       p.fields[0][0]==PxVec3(linear,0,0) && p.fields[1][0]==PxVec3(0,0,angular);
            };
            if(!check(2,5,3) || !api.rollback(scene,gpu,p,ids)) return false;
            if(replace)
            {
                p.fields[0][0]=PxVec3(7,0,0);
                p.fields[1][0]=PxVec3(0,0,9);
                if(!api.submit(scene,gpu,p,replace)) return false;
                body.setCMassLocalPose(PxTransform(.125f,0,0));
            }
            if(!check(2,replace==2?7.f:5.f,replace==4?9.f:3.f) || !step() ||
               !check(2.03125f,replace==2?7.f:2.f,replace==4?9.f:0.f) ||
               !step() || !check(2.03125f,replace==2?7.f:0.f,replace==4?9.f:0.f)) return false;
            // No queued edit may leak through removal and node reuse.
            body.setKinematicTarget(PxTransform(3.f,0,0));
            scene.removeActor(body);
            if(!scene.addActor(body)) return false;
            ids[0]=body.getGPUIndex();
            if(!api.refresh(gpu,ids) || !check(2.03125f,0,0) || !step() || !check(2.03125f,0,0)) return false;
        }
    }
#endif
    // A Vulkan atomic pose + torque batch uses the current mass frame.
    // A following single torque still uses the last uploaded local frame
    // until the simulation succeeds. Test both with diagonal inertia and
    // a rotation mapping the local z axis onto the world x axis.
    if((mode&4096) && !(mode&6))
    {
        w.scene->removeActor(*w.body[1]);
        PX_RELEASE(w.body[1]);
        if(!add(1)) return false;
        for(auto* actor:w.body)
        {
            actor->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,false);
            actor->wakeUp();
        }
        if(!step()) return false;
        Packet p={};
        for(PxU32 i=0;i<count;++i)
        {
            ids[i]=w.body[count-1-i]->getGPUIndex();
            p.pose[i]=PxTransform(float(2-i),0,0);
            for(auto& field:p.fields) field[i]=PxVec3(0.f);
        }
        p.fields[3][1]=PxVec3(1,0,0);
        auto& body=*w.body[1];
        body.setCMassLocalPose(PxTransform(PxVec3(0),PxQuat(.5f,.5f,.5f,.5f)));
        const bool replace=(mode&8192)!=0;
        if(!api.refresh(gpu,ids) || !api.submit(*w.scene,gpu,p,31) ||
           (replace && !api.submit(*w.scene,gpu,p,16)) || !step()) return false;
        const float first=replace?1.f/128.f:1.f/512.f;
        auto check=[&](float x)
        {
#ifdef TEST_DEVICE_MOTION
            Packet sample={};
            if(!api.submit(*w.scene,gpu,sample,0)) return false;
            const auto v=sample.fields[1][1];
#else
            const auto v=body.getAngularVelocity();
#endif
            return v.isFinite() && (v-PxVec3(x,0,0)).magnitude()<=1e-8f;
        };
        if(!check(first) || !api.submit(*w.scene,gpu,p,16) || !step() || !check(first+1.f/512.f)) return false;
#ifndef TEST_DEVICE_MOTION
        // Native scenes also permit a CPU teleport and origin shift.
        // The next local edit must preserve both the new position and
        // orientation. The two cyclic rotations map local y onto world x
        // until the next upload replaces the previous device mass frame.
        body.setAngularVelocity(PxVec3(0.f));
        body.setCMassLocalPose(PxTransform(PxIdentity));
        const PxQuat q(.5f,.5f,.5f,.5f);
        body.setGlobalPose(PxTransform(PxVec3(1,0,0),q));
        w.scene->shiftOrigin(PxVec3(.125f,0,0));
        body.setCMassLocalPose(PxTransform(PxVec3(.125f,0,0)));
        const auto current=body.getGlobalPose();
        if(!(current.q==q) || !(current.p==PxVec3(.875f,0,0)) ||
           !api.submit(*w.scene,gpu,p,16) || !step() || !check(1.f/256.f)) return false;
#endif
    }
    // The native Vulkan API can address newly inserted actors before
    // their first simulation. Last-frame state never belongs to them.
    if(mode==132 || mode==133)
    {
        for(PxU32 cycle=0;cycle<2;++cycle)
        {
            w.body[1]->setMass(32);
            w.scene->removeActor(*w.body[1]);
            PX_RELEASE(w.body[1]);
            if((cycle && !step()) || !add(1)) return false;
            auto* actor=w.body[1];
            actor->setMass(2);
            actor->setMass(8);
            actor->setMassSpaceInertiaTensor(PxVec3(4.f));
            ids[1]=actor->getGPUIndex();
            Packet p={};
            for(auto& field:p.fields) for(auto& v:field) v=PxVec3(0.f);
            p.fields[2][1]=PxVec3(2,0,0);
            p.fields[3][1]=PxVec3(1,0,0);
            if(!api.refresh(gpu,ids) || !api.submit(*w.scene,gpu,p,8,0,true) || !api.submit(*w.scene,gpu,p,16,0,true) ||
               !step()) return false;
#ifdef TEST_DEVICE_MOTION
            if(!api.submit(*w.scene,gpu,p,0) || p.fields[0][1].x!=.00390625f || p.fields[1][1].x!=.00390625f) return false;
#else
            if(actor->getLinearVelocity().x!=.00390625f || actor->getAngularVelocity().x!=.00390625f) return false;
#endif
        }
    }
#endif
    return true;
}
}
int main(int argc,char** argv)
{
#ifdef TEST_KINEMATIC_MASS_FRAME
    PxU32 modes[24],n=0;
    for(PxU32 edits:{0u,8192u,24576u})
        for(PxU32 mask=8;mask<16;++mask) modes[n++]=4096u|128u|edits|mask;
#elif defined(TEST_KINEMATIC_LOADS)
    // Separate force and torque calls with and without retention. Test
    // steady state, writes between switch and step, mass edits, repeated
    // switches with node reuse, and immediate actor replacement.
    PxU32 modes[60],n=0;
    for(PxU32 variant:{0u,256u,512u,1024u,3072u})
        for(PxU32 mask=4;mask<16;++mask) modes[n++]=128u|variant|mask;
#elif defined(TEST_KINEMATIC_DIRTY_REMOVE)
    // Independent 5.9.1 diagnostic. The new CUDA actor can report NaNs
    // if the removed actor had an outstanding mass edit.
    const PxU32 modes[]={1156,1157,1158,1159,1160,1161,1162,1163,1164,1165,1166,1167};
#elif defined(TEST_KINEMATIC_CPU_TARGET)
    const PxU32 modes[]={4,5,6,7};
#elif defined(TEST_KINEMATIC_REBIND)
    const PxU32 modes[]={0,1,2,3,8,9,10,11};
#else
    // PGS/TGS, automatic sleeping on/off, first kinematic touching a
    // dynamic, post-switch wake, partial linear or angular replacement.
    const PxU32 modes[]={0,1,2,3,8,9,10,11,16,17,18,19,48,49,50,51,80,81,82,83};
#endif
    return sceneTraceMain(argc,argv,"Direct kinematic",modes,run);
}
