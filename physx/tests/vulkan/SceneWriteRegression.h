// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneReadRegression.h"
#include <limits>

namespace sceneread {
#ifdef TEST_CUDA
bool write(DeviceContext& ctx,PxScene& scene,const Results& r,unsigned n,unsigned mask)
{
    using C=Ext::PxCudaHelpersExt;
    auto* indices=C::allocDeviceBuffer<Index>(ctx,n);
    auto* input=C::allocDeviceBuffer<float>(ctx,size);
    auto* src=C::allocPinnedHostBuffer<Results>(ctx,1);
    bool ok=indices && input && src;
    if(ok)
    {
        std::memcpy(src,&r,sizeof(r));
        C::copyHToD(ctx,indices,src->nodes,n);
        C::copyHToD(ctx,input,src->data,size);
        {
            PxScopedCudaLock lock(ctx);
            ok=ctx.getCudaContext()->streamSynchronize(nullptr)==0;
        }
        for(unsigned k=0;k<fields;++k)
            if(mask&(1u<<k))
                ok&=scene.getDirectGPUAPI().setRigidDynamicData(input+offsets[k],indices,
                    PxRigidDynamicGPUAPIWriteType::Enum(k),n);
    }
    if(src) C::freePinnedHostBuffer(ctx,src);
    if(indices) C::freeDeviceBuffer(ctx,indices);
    if(input) C::freeDeviceBuffer(ctx,input);
    return ok;
}
#endif

void setInput(Results& r,unsigned i,Index node,const PxTransform& pose,const PxVec3& lin,const PxVec3& ang,
              const PxVec3& force,const PxVec3& torque)
{
    r.nodes[i]=node;
    std::memcpy(r.data+offsets[0]+i*7,&pose,28);
    std::memcpy(r.data+offsets[1]+i*3,&lin,12);
    std::memcpy(r.data+offsets[2]+i*3,&ang,12);
    std::memcpy(r.data+offsets[3]+i*3,&force,12);
    std::memcpy(r.data+offsets[4]+i*3,&torque,12);
}

#ifndef TEST_CUDA
bool writeEdges(PxPhysics& physics,DeviceContext& ctx)
{
    Client client;
    if(!client.init(ctx)) return false;
    Dispatcher dispatcher;
    ContactLog log;
    PxSceneDesc d(physics.getTolerancesScale());
    d.cpuDispatcher=&dispatcher;
    d.filterShader=notifyContacts;
    d.simulationEventCallback=&log;
    d.solverType=PxSolverType::eTGS;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    d.gravity=PxVec3(0);
    auto* scene=PxCreateVulkanScene(physics,d,ctx);
    if(!scene) return false;
    auto* mat=physics.createMaterial(0.5f,0.5f,0);
    auto* shape=physics.createShape(PxSphereGeometry(0.5f),*mat);
    auto create=[&](float x,bool kin) {
        auto* a=physics.createRigidDynamic(PxTransform(PxVec3(x,0,0)));
        a->attachShape(*shape);
        if(kin) a->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        a->setLinearDamping(0);
        scene->addActor(*a);
        return a;
    };
    auto* a=create(2,false);
    auto* b=create(5,false);
    auto* k=create(8,true);
    Results r={};
    const PxVec3 zero(0);
    auto set=[&](unsigned i,PxRigidDynamic* actor,float x) {
        setInput(r,i,actor->getGPUIndex(),PxTransform(PxVec3(x,0,0)),zero,zero,zero,zero);
    };
    auto step=[&]() {
        scene->simulate(1.f/64);
        return scene->fetchResults(true);
    };
    auto query=[&](float x,PxRigidDynamic* expected) {
        PxRaycastBuffer hit;
        return scene->raycast(PxVec3(x,0,2),PxVec3(0,0,-1),4.f,hit) && hit.block.actor==expected &&
               PxAbs(hit.block.distance-1.5f)<1.e-5f;
    };
    auto require=[](bool ok,unsigned line) {
        if(!ok) std::fprintf(stderr,"Rigid write edge failure at %u\n",line);
        return ok;
    };
    // No previous solve or acceleration reporting. The first write must
    // initialize SDK state too, and the force must only affect one step.
    setInput(r,0,a->getGPUIndex(),PxTransform(PxVec3(1,0,0)),PxVec3(1,0,0),zero,PxVec3(16,0,0),zero);
    if(!require(client.write(ctx,*scene,r,1,31) && query(1,a) && step() &&
       a->getLinearVelocity().x==1.25f && step() && a->getLinearVelocity().x==1.25f,__LINE__)) return false;
    a->putToSleep();
    const auto old=a->getGlobalPose();
    const auto prior=b->getGlobalPose();
    auto unchanged=[&]() {
        return a->isSleeping() && a->getGlobalPose().p==old.p && b->getGlobalPose().p==prior.p &&
               a->getLinearVelocity().isZero() && query(old.p.x,a);
    };
    // The last workgroup contains the bad index. The first target must
    // not be changed or awakened when validation rejects a different one.
    set(0,a,3);
    for(unsigned i=1;i<129;++i) set(i,b,4);
    if(!require(client.write(ctx,*scene,r,129,31,1u<<25) && unchanged(),__LINE__)) return false;
    r.nodes[1]=PX_MAX_U32;
    if(!require(client.write(ctx,*scene,r,2,31,1u<<24) && unchanged(),__LINE__)) return false;
    set(1,b,4);
    r.data[offsets[0]+10]=0;
    if(!require(client.write(ctx,*scene,r,2,31,1u<<26) && unchanged(),__LINE__)) return false;
    set(1,b,4);
    r.data[offsets[3]+3]=std::numeric_limits<float>::quiet_NaN();
    if(!require(client.write(ctx,*scene,r,2,31,1u<<26) && unchanged(),__LINE__)) return false;
    set(1,k,10);
    if(!require(client.write(ctx,*scene,r,2,31,1u<<28) && unchanged(),__LINE__)) return false;
    // Finite body inputs can still overflow in a child shape. Invalidate
    // the transaction after the pose kernel and before the resident commit.
    auto* child=physics.createShape(PxSphereGeometry(0.25f),*mat,true,PxShapeFlag::eSCENE_QUERY_SHAPE);
    b->attachShape(*child);
    child->setLocalPose(PxTransform(PxVec3(2.e38f,0,0)));
    set(1,b,2.e38f);
    if(!require(client.write(ctx,*scene,r,2,1,1u<<27) && unchanged(),__LINE__)) return false;
    child->setLocalPose(PxTransform(PxVec3(0,2,0)));
    b->detachShape(*child);
    child->release();
    // Two independent pose transactions without a solve between them,
    // followed by a real broadphase insertion and a lost touch.
    set(0,k,10);
    if(!require(client.write(ctx,*scene,r,1,1) && query(10,k),__LINE__)) return false;
    set(0,a,4.125f);
    if(!require(client.write(ctx,*scene,r,1,1) && !a->isSleeping() && query(4.125f,a) &&
       step() && log.found==1 && log.valid,__LINE__)) return false;
    set(0,a,1);
    if(!require(client.write(ctx,*scene,r,1,7) && step() && log.lost==1 && log.valid,__LINE__)) return false;
    const Index removed=a->getGPUIndex();
    a->release();
    r.nodes[0]=removed;
    if(!require(client.write(ctx,*scene,r,1,1,1u<<24),__LINE__)) return false;
    a=create(0,false);
    set(0,a,1);
    if(!require(client.write(ctx,*scene,r,1,1) && step() && query(1,a),__LINE__)) return false;
    a->release(); b->release(); k->release();
    shape->release(); mat->release();
    scene->release();
    std::puts("Scene rigid writes: rollback, shape overflow, sleep, kinematic poses, queries, found/lost and reuse passed");
    return true;
}
#endif

bool writeTrace(PxPhysics& physics,DeviceContext& ctx,FILE* trace,unsigned mode,bool directMode)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=notifyContacts;
    desc.solverType=mode==1 ? PxSolverType::ePGS : PxSolverType::eTGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_BODY_ACCELERATIONS|PxSceneFlag::eDISABLE_SLEEPING;
    if(mode==2) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    desc.gravity=PxVec3(0,-9.81f,0);
    if(directMode) desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=physics.createScene(desc);
#else
    Client client;
    if(!client.init(ctx)) return false;
    auto* scene=PxCreateVulkanScene(physics,desc,ctx);
#endif
    if(!scene) return false;
    auto* mat=physics.createMaterial(0.5f,0.5f,0);
    auto* shape=physics.createShape(PxSphereGeometry(0.125f),*mat);
    mat->release();
    PxRigidDynamic* actors[bodies];
    for(unsigned i=0;i<bodies;++i)
    {
        auto* a=actors[i]=physics.createRigidDynamic(PxTransform(PxVec3(float(i%17),float(i/17),0)));
        a->attachShape(*shape);
        a->setCMassLocalPose(PxTransform(PxVec3(0.01f,-0.04f,0),PxQuat(0.15f,PxVec3(1,0,0))));
        a->setMass(2.f+float(i%3));
        a->setMassSpaceInertiaTensor(PxVec3(2,4,8));
        if(i%3==0) a->setRigidBodyFlag(PxRigidBodyFlag::eRETAIN_ACCELERATIONS,true);
        scene->addActor(*a);
    }
    shape->release();
    scene->simulate(1.f/64);
    if(!scene->fetchResults(true)) return false;
    Results r={};
    const unsigned masks[]={31,0,0,8,16,4,2,1,0};
    for(unsigned frame=0;frame<9;++frame)
    {
        const unsigned n=frame==0 ? bodies : 133;
        if(masks[frame])
        {
            for(unsigned i=0;i<n;++i)
            {
                const unsigned j=(i*107+frame)%bodies;
                const PxTransform pose(PxVec3(float(j%17),float(j/17),frame ? 3.f : 1.f),
                                       PxQuat(0.04f*float(j%11),PxVec3(0,1,0)));
                setInput(r,i,actors[j]->getGPUIndex(),pose,PxVec3(0.125f,float(j%7)*0.03125f,float(frame)*0.125f),
                         PxVec3(0.15f,0.03f*float(frame),-0.05f),PxVec3(float(j%5)-2,4.f+float(frame),1),
                         PxVec3(0.25f,-1,float(frame)+0.75f));
            }
#ifdef TEST_CUDA
            if(!write(ctx,*scene,r,n,masks[frame])) return false;
#else
            if(!client.write(ctx,*scene,r,n,masks[frame])) return false;
#endif
        }
        // Read before integration too, to distinguish actor-space conversion
        // from errors introduced by solver and velocity history.
        if(frame!=0)
        {
            scene->simulate(1.f/64);
            if(!scene->fetchResults(true)) return false;
        }
        for(unsigned i=0;i<count;++i) r.nodes[i]=actors[(i*101+frame)%bodies]->getGPUIndex();
#ifdef TEST_CUDA
        if(!read(ctx,*scene,r)) return false;
#else
        if(!client.read(ctx,*scene,r,frame%2!=0)) return false;
#endif
        for(unsigned i=0;i<bodies;++i)
        {
            std::fprintf(trace,"dw %u %u %u",mode,frame,i);
            for(unsigned k=0;k<fields;++k)
            {
                const unsigned len=k ? 3 : 7;
                for(unsigned j=0;j<len;++j) std::fprintf(trace," %.9g",r.data[offsets[k]+i*len+j]);
            }
            std::fputc('\n',trace);
        }
    }
    for(auto* a:actors) a->release();
    scene->release();
    return true;
}
}
