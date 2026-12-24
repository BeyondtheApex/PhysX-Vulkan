// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneReadRegression.h"

namespace scened6 {
using namespace sceneread;
static_assert(sizeof(PxD6JointGPUIndex)==sizeof(Index),"joint ID stride");
bool breaks(unsigned index) { return index%31==2 && index%11!=3; }

#ifndef TEST_CUDA
bool check(const Results& r,unsigned i,PxD6Joint& joint,unsigned mask,bool zero=false)
{
    PxVec3 force(0),torque(0);
    if(!zero) joint.getConstraint()->getForce(force,torque);
    for(unsigned k=0;k<2;++k) if(mask&(1u<<k))
    {
        const auto& v=k ? torque : force;
        for(unsigned j=0;j<3;++j)
        {
            const float got=r.data[offsets[k]+3*i+j];
            if(got!=v[j])
            {
                std::fprintf(stderr,"D6 joint %u element %u field %u/%u got %.9g wanted %.9g\n",
                    unsigned(joint.getGPUIndex()),i,k,j,got,v[j]);
                return false;
            }
        }
    }
    return true;
}

bool edgeCases(PxPhysics& physics,DeviceContext& ctx)
{
    Client client;
    if(!client.init(ctx)) return false;
    Dispatcher dispatcher;
    PxSceneDesc d(physics.getTolerancesScale());
    d.cpuDispatcher=&dispatcher;
    d.filterShader=notifyContacts;
    d.solverType=PxSolverType::eTGS;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    d.gravity=PxVec3(0,-8,0);
    auto* scene=PxCreateVulkanScene(physics,d,ctx);
    if(!scene) return false;
    auto* mat=physics.createMaterial(0,0,0);
    auto* shape=physics.createShape(PxSphereGeometry(0.125f),*mat);
    mat->release();
    PxRigidDynamic* a[4];
    for(unsigned i=0;i<4;++i)
    {
        a[i]=physics.createRigidDynamic(PxTransform(0,0,float(i)*4));
        a[i]->attachShape(*shape);
        scene->addActor(*a[i]);
    }
    shape->release();
    const PxTransform arm(0.25f,0,0);
    auto world=[&](unsigned i) { return a[i]->getGlobalPose()*arm; };
    auto* anchor=PxD6JointCreate(physics,nullptr,world(0),a[0],arm);
    auto* fixed=PxFixedJointCreate(physics,nullptr,world(1),a[1],arm);
    auto* j=PxD6JointCreate(physics,nullptr,world(2),a[2],arm);
    if(!anchor || !fixed || !j) return false;
    const Index id=j->getGPUIndex();
    Results r={};
    auto step=[&]() {
        scene->simulate(1.f/64);
        return scene->fetchResults(true);
    };
    auto sample=[&](bool zero) {
        for(auto& node:r.nodes) node=j->getGPUIndex();
        if(!client.read(ctx,*scene,r,true,false,3)) return false;
        for(unsigned i=0;i<count;++i) if(!check(r,i,*j,3,zero)) return false;
        return zero || (r.data[offsets[0]+1]!=0 && r.data[offsets[1]+2]!=0);
    };
    auto reject=[&](Index bad,bool async) {
        for(auto& node:r.nodes) node=anchor->getGPUIndex();
        r.nodes[count-1]=bad;
        return client.read(ctx,*scene,r,async,true,3);
    };
    PxVulkanD6Read query;
    query.indices=client.indices.buffer;
    query.indexBytes=4*(count+1);
    query.indexOffset=4;
    query.data=client.data.buffer;
    query.dataBytes=4*size;
    query.count=count;
    query.statusOffset=4;
    auto accepted=[&]() { return PxGetVulkanD6JointData(*scene,ctx,query); };
    if(accepted()) return false;
    query.offsets[0]=4;
    if(accepted()) return false;
    query.offsets[0]=query.offsets[1]=4*offsets[0];
    if(accepted()) return false;
    query.offsets[1]=4*offsets[1];
    query.signal=client.consumer;
    query.statusOffset=VK_WHOLE_SIZE;
    if(accepted()) return false;
    query.statusOffset=4;
    if(!sample(true) || !step() || !sample(false)) return false;
    const Index hole=id-1;
    if(hole==anchor->getGPUIndex() || !reject(hole,true) || !reject(PX_MAX_U32,false) || !sample(false)) return false;
    j->setActors(nullptr,a[3]);
    j->setLocalPose(PxJointActorIndex::eACTOR0,world(3));
    if(j->getGPUIndex()!=id || !sample(true) || !step() || !sample(false)) { std::fprintf(stderr,"D6 rebind failed\n"); return false; }
    a[3]->putToSleep();
    // The transition frame still solves the edge. Change gravity so that
    // a stale impulse cannot satisfy the last active report check.
    scene->setGravity(PxVec3(0,-16,0));
    if(!step() || !a[3]->isSleeping() || !sample(false) || r.data[offsets[0]+1]!=-16 ||
       !step() || !a[3]->isSleeping() || !sample(true)) return false;
    a[3]->wakeUp();
    if(!step() || !sample(false)) return false;
    j->release();
    if(!reject(id,true) || !step()) return false;
    j=PxD6JointCreate(physics,nullptr,world(2),a[2],arm);
    if(!j || j->getGPUIndex()!=id || !sample(true) || !step() || !sample(false)) return false;

    // The last sample left valid indices on device. Keep the consumer
    // outstanding while the scene discards the solver's source buffers.
    std::memcpy(client.host.mapped,r.nodes,sizeof(r.nodes));
    VkSubmitInfo info={};
    info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
    info.commandBufferCount=1;
    info.pCommandBuffers=client.cmds;
    info.signalSemaphoreCount=1;
    info.pSignalSemaphores=&client.producer;
    query.wait=client.producer;
    if(PxSubmitVulkan(ctx,info)!=VK_SUCCESS || !accepted()) return false;
    j->release();
    fixed->release();
    anchor->release();
    for(auto* actor:a) actor->release();
    scene->release();
    VkPipelineStageFlags stage=VK_PIPELINE_STAGE_TRANSFER_BIT;
    info.signalSemaphoreCount=0;
    info.pCommandBuffers=client.cmds+1;
    info.waitSemaphoreCount=1;
    info.pWaitSemaphores=&client.consumer;
    info.pWaitDstStageMask=&stage;
    if(PxSubmitVulkan(ctx,info,client.fence)!=VK_SUCCESS ||
       vkWaitForFences(client.device,1,&client.fence,VK_TRUE,10000000000ull)!=VK_SUCCESS) return false;
    const auto* words=static_cast<unsigned*>(client.host.mapped)+count;
    if(words[1]) return false;
    for(unsigned k=0;k<2;++k)
        if(std::memcmp(words+offsets[k],r.data+offsets[k],count*sizeof(PxVec3))) return false;
    std::puts("D6 read validation, rebinding, sleep, ID reuse and deferred consumption passed");
    return true;
}
#endif

bool traceReads(PxPhysics& physics,DeviceContext& ctx,FILE* trace,PxSolverType::Enum solver,bool directMode)
{
    Dispatcher dispatcher;
    PxSceneDesc d(physics.getTolerancesScale());
    d.cpuDispatcher=&dispatcher;
    d.filterShader=notifyContacts;
    d.solverType=solver;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.gravity=PxVec3(0,-8,0);
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
    if(directMode) d.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
#ifdef TEST_CUDA
    d.cudaContextManager=&ctx;
    auto* scene=physics.createScene(d);
#else
    Client client;
    if(!client.init(ctx)) return false;
    auto* scene=PxCreateVulkanScene(physics,d,ctx);
#endif
    if(!scene) return false;
    auto* mat=physics.createMaterial(0,0,0);
    auto* shape=physics.createShape(PxSphereGeometry(0.125f),*mat);
    mat->release();
    PxRigidDynamic* actors[bodies];
    PxD6Joint* joints[bodies];
    for(unsigned i=0;i<bodies;++i)
    {
        const PxVec3 pos(0,0,2.f*float(i));
        auto* a=actors[i]=physics.createRigidDynamic(PxTransform(pos));
        a->attachShape(*shape);
        a->setMass(1.f+float(i%4));
        a->setLinearVelocity(PxVec3(0.25f*float(i%5),0,-0.125f));
        a->setAngularVelocity(PxVec3(0,0,0.5f));
        scene->addActor(*a);
        const PxVec3 lever(0.25f,0,0);
        const PxTransform arm(lever),world(pos+lever);
        auto* j=joints[i]=i%2 ? PxD6JointCreate(physics,a,arm,nullptr,world) :
                                PxD6JointCreate(physics,nullptr,world,a,arm);
        if(!j) return false;
        if(i%7==1) j->setMotion(PxD6Axis::eZ,PxD6Motion::eFREE);
        if(i%11==3) j->setConstraintFlag(PxConstraintFlag::eDISABLE_CONSTRAINT,true);
        else if(breaks(i)) j->setBreakForce(1,PX_MAX_F32);
    }
    shape->release();
    Results r={};
    unsigned nonzero[2]={};
    bool ok=true;
    for(unsigned f=0;f<6 && ok;++f)
    {
        scene->simulate(f%2 ? 1.f/128 : 1.f/64);
        if(!scene->fetchResults(true)) { ok=false; break; }
        for(unsigned i=0;i<count;++i)
            r.nodes[i]=joints[(101*i+13*f)%bodies]->getGPUIndex();
#ifdef TEST_CUDA
        if(!read(ctx,*scene,r,true)) { ok=false; break; }
#else
        if(!client.read(ctx,*scene,r,f%2!=0,false,3)) { ok=false; break; }
#endif
        for(unsigned i=0;i<count && ok;++i)
        {
            const unsigned index=(101*i+13*f)%bodies;
            // CUDA Direct GPU returns the breaking impulse once. Unlike
            // getForce(), subsequent reads do not keep the old writeback.
            const bool inactive=f && breaks(index);
            if(joints[index]->getConstraint()->getFlags().isSet(PxConstraintFlag::eBROKEN)!=breaks(index))
            { ok=false; break; }
#ifndef TEST_CUDA
            ok=check(r,i,*joints[index],3,inactive);
#endif
            std::fprintf(trace,"dj %u %u %u %u",unsigned(solver),f,i,index);
            for(unsigned k=0;k<2;++k)
            {
                const float* v=r.data+offsets[k]+3*i;
                if(v[0] || v[1] || v[2])
                {
                    if(inactive) ok=false;
                    ++nonzero[k];
                }
                else if(breaks(index) && f==0 && k==0) ok=false;
                std::fprintf(trace," %.9g %.9g %.9g",v[0],v[1],v[2]);
            }
            std::fputc('\n',trace);
        }
#ifndef TEST_CUDA
        // Reuse the same ID map with different output selections.
        const unsigned mask=1u<<(f%2);
        if(!client.read(ctx,*scene,r,f%2==0,false,mask)) ok=false;
        for(unsigned i=0;i<count && ok;++i)
        {
            const unsigned index=(101*i+13*f)%bodies;
            ok=check(r,i,*joints[index],mask,f && breaks(index));
        }
#endif
    }
    std::printf("Direct D6 %u: nonzero forces %u torques %u\n",unsigned(solver),nonzero[0],nonzero[1]);
    for(auto* j:joints) j->release();
    for(auto* a:actors) a->release();
    scene->release();
    return ok && nonzero[0]>=count && nonzero[1]>=count;
}
}
