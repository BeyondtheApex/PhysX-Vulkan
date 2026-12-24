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
        if(!nodes.init(d,count*4,true) || !data.init(d,sizeof(Packet),true)) return false;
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
        for(PxU32 kind=0;kind<4;kind++)
        {
            Packet edits=original;
            for(PxU32 i=0;i<count;i++)
            {
                edits.pose[i].p.x+=8;
                edits.fields[0][i]=PxVec3(12);
                edits.fields[1][i]=PxVec3(-7);
            }
            if(kind==0) indices[2]=PX_MAX_U32;
            if(kind==1) indices[2]=indices[0];
            if(kind==2) edits.fields[1][2].z=std::numeric_limits<float>::quiet_NaN();
            if(!submit(scene,gpu,edits,kind==3?15:7,1u<<(kind==3?28:24+kind))) return false;
            if(!refresh(gpu,ids) || !submit(scene,gpu,edits,0) || std::memcmp(&edits,&original,sizeof(Packet))) return false;
        }
        return true;
    }
#endif
    bool submit(PxScene& scene,Context& gpu,Packet& p,PxU32 mask,PxU32 expected=0)
    {
#ifdef TEST_CUDA
        PX_UNUSED(expected);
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
#ifdef TEST_CUDA
    desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
    desc.cudaContextManager=&gpu;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,gpu);
#endif
    if(!w.scene) return false;
    auto add=[&](PxU32 i)
    {
        auto* b=w.body[i]=sdk.createRigidDynamic(PxTransform((mode&8) && i==1?.25f:float(i),0,0));
        auto* mat=sdk.createMaterial(.25f,.125f,0);
        auto* shape=b && mat?PxRigidActorExt::createExclusiveShape(*b,PxSphereGeometry(.125f),*mat):nullptr;
        PX_RELEASE(mat);
        if(!shape) return false;
        b->setLinearDamping(0);
        b->setAngularDamping(0);
        if(i!=1) b->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        return w.scene->addActor(*b);
    };
    for(PxU32 i=0;i<count;i++) if(!add(i)) return false;
    auto step=[&]() { return w.scene->simulate(1.f/64.f) && w.scene->fetchResults(true); };
    if(!step()) return false;
    PxU32 ids[count]={w.body[2]->getGPUIndex(),w.body[1]->getGPUIndex(),w.body[0]->getGPUIndex()};
    Direct api;
    if(!api.init(gpu,ids)) return false;
    for(PxU32 frame=0;frame<10;frame++)
    {
        Packet p={};
        if(frame==0 || frame==2 || frame==4)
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
    return true;
}
}
int main(int argc,char** argv)
{
#ifdef TEST_KINEMATIC_CPU_TARGET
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
