// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace sceneart {
static bool run(PxPhysics& physics,DeviceContext& context,unsigned mode,FILE* trace)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.gravity=PxVec3(.2f,-9.81f,.1f);
    desc.filterShader=filter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    if(mode&2) desc.flags|=PxSceneFlag::eSOLVE_ARTICULATION_CONTACT_LAST;
    if(mode&4) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene) return false;
    auto* material=physics.createMaterial(.4f,.3f,.1f);
    if(!material) return false;
    PxRigidDynamic* rigid=nullptr;
    if(mode&2)
    {
        rigid=physics.createRigidDynamic(PxTransform(PxVec3(12,1,0)));
        auto* box=physics.createShape(PxBoxGeometry(.1f,.2f,.3f),*material);
        if(!rigid || !box || !rigid->attachShape(*box) || !scene->addActor(*rigid)) return false;
        rigid->setSolverIterationCounts(6,3);
        box->release();
    }
    constexpr unsigned trees=3,n=4;
    PxArticulationReducedCoordinate* arts[trees]={};
    PxArticulationLink* links[trees][n]={};
    PxArticulationCache* cache[trees]={};
    using Axis=PxArticulationAxis;
    using Type=PxArticulationJointType;
    for(unsigned t=0;t<trees;++t)
    {
        auto* art=arts[t]=physics.createArticulationReducedCoordinate();
        if(!art) return false;
        art->setSolverIterationCounts(4,2);
        art->setArticulationFlag(PxArticulationFlag::eFIX_BASE,t!=0);
        art->setArticulationFlag(PxArticulationFlag::eDRIVE_LIMITS_ARE_FORCES,t==0);
        for(unsigned i=0;i<n;++i)
        {
            auto* parent=i?links[t][(i-1)/2]:nullptr;
            auto* link=links[t][i]=art->createLink(parent,PxTransform(PxVec3(float(i),float(2+t),0)));
            if(!link) return false;
            link->setMass(1.f+float(i)*.25f);
            link->setMassSpaceInertiaTensor(PxVec3(.4f,.6f,.7f));
            if(i==3)
            {
                link->setCMassLocalPose(PxTransform(PxVec3(.125f,0,0)));
                auto* shape=physics.createShape(PxSphereGeometry(.08f),*material,true);
                if(!shape) return false;
                shape->setLocalPose(PxTransform(PxVec3(.25f,0,0)));
                if(!link->attachShape(*shape)) return false;
                shape->release();
            }
            if(!i) continue;
            auto* j=link->getInboundJoint();
            j->setParentPose(PxTransform(PxVec3(.5f,0,0)));
            j->setChildPose(PxTransform(PxVec3(-.5f,0,0)));
            if(i==3) { j->setJointType(Type::eFIX); continue; }
            if(t==2 && i==1)
            {
                j->setJointType(Type::eSPHERICAL);
                j->setChildPose(PxTransform(PxVec3(-.5f,0,0),PxQuat(.5f,.5f,.5f,.5f)));
                j->setParentPose(PxTransform(PxVec3(.5f,0,0),PxQuat(.5f,.5f,.5f,.5f)));
                for(auto axis:{Axis::eTWIST,Axis::eSWING1,Axis::eSWING2})
                {
                    j->setMotion(axis,PxArticulationMotion::eFREE);
                    j->setJointVelocity(axis,.1f);
                    j->setArmature(axis,.04f);
                }
                continue;
            }
            j->setJointType(i==1?Type::eREVOLUTE:Type::ePRISMATIC);
            auto axis=i==1?Axis::eSWING2:Axis::eY;
            j->setMotion(axis,PxArticulationMotion::eLIMITED);
            j->setLimitParams(axis,PxArticulationLimit(-.35f,.35f));
            j->setJointVelocity(axis,.2f);
            j->setArmature(axis,.02f);
            j->setDriveParams(axis,PxArticulationDrive(20.f,2.f,12.f));
            j->setDriveTarget(axis,.1f);
        }
        if(!scene->addArticulation(*art)) return false;
        cache[t]=art->createCache();
        if(!cache[t] || art->getDofs()!=(t==2?4u:2u)) return false;
    }
    bool ok=true;
    for(unsigned frame=0;frame<12 && ok;++frame)
    {
        if(frame==3) links[1][1]->getInboundJoint()->setDriveTarget(Axis::eSWING2,-.15f);
        if(frame==4)
        {
            arts[2]->copyInternalStateToCache(*cache[2],PxArticulationCacheFlag::eFORCE);
            cache[2]->jointForce[1]=.35f;
            arts[2]->applyCache(*cache[2],PxArticulationCacheFlag::eFORCE);
        }
        if(frame==6) links[0][2]->addForce(PxVec3(1,2,3));
        scene->simulate(1.f/60.f);
        PxU32 error=0;
        if(!scene->fetchResults(true,&error) || error) { ok=false; break; }
        for(unsigned t=0;t<trees;++t)
        {
            auto& art=*arts[t];
            auto& c=*cache[t];
            art.copyInternalStateToCache(c,PxArticulationCacheFlag::eALL|PxArticulationCacheFlag::eLINK_INCOMING_JOINT_FORCE);
            std::vector<float> out;
            auto add=[&](PxVec3 v){ out.insert(out.end(),{v.x,v.y,v.z}); };
            out.push_back(art.getWakeCounter());
            out.push_back(art.isSleeping()?1.f:0.f);
            for(unsigned i=0;i<art.getDofs();++i)
                out.insert(out.end(),{c.jointPosition[i],c.jointVelocity[i],c.jointAcceleration[i]});
            for(auto* link:links[t])
            {
                const auto i=link->getLinkIndex();
                const auto p=link->getGlobalPose();
                if(link==links[t][3])
                {
                    PxRaycastBuffer hit;
                    const PxVec3 start=p.transform(PxVec3(.25f,0,0))+PxVec3(0,0,1);
                    if(!scene->raycast(start,PxVec3(0,0,-1),2.f,hit) || hit.block.actor!=link ||
                       PxAbs(hit.block.distance-.92f)>1.e-5f) ok=false;
                }
                add(p.p);
                out.insert(out.end(),{p.q.x,p.q.y,p.q.z,p.q.w});
                add(link->getLinearVelocity());
                add(link->getAngularVelocity());
                add(c.linkAcceleration[i].linear);
                add(c.linkAcceleration[i].angular);
                add(c.linkIncomingJointForce[i].force);
                add(c.linkIncomingJointForce[i].torque);
                const auto acc=art.getLinkAcceleration(i);
                if(acc.linear!=c.linkAcceleration[i].linear || acc.angular!=c.linkAcceleration[i].angular ||
                   link->getLinearVelocity()!=c.linkVelocity[i].linear || link->getAngularVelocity()!=c.linkVelocity[i].angular) ok=false;
            }
            if(std::fprintf(trace,"art %u %u %u",mode,frame,t)<0) ok=false;
            for(float value:out) if(std::fprintf(trace," %.9g",double(value))<0) ok=false;
            if(std::fputc('\n',trace)==EOF) ok=false;
        }
    }
    for(unsigned t=0;t<trees;++t)
    {
        cache[t]->release();
        arts[t]->release();
    }
    if(rigid) rigid->release();
    material->release();
    scene->release();
    std::printf("public articulation mode %u %s\n",mode,ok?"passed":"FAILED");
    return ok;
}
#ifndef TEST_CUDA
// An independent articulation solve is invalid once a contact impulse
// can cross into the rigid solver. No velocities or poses may leak out.
static bool rejectCoupled(PxPhysics& physics,DeviceContext& context,Errors& errors)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.gravity=PxVec3(0,-9.81f,0);
    desc.filterShader=filter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=PxSolverType::eTGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    auto* scene=PxCreateVulkanScene(physics,desc,context);
    if(!scene) return false;
    auto* art=physics.createArticulationReducedCoordinate();
    auto* material=physics.createMaterial(.4f,.3f,.1f);
    if(!art || !material) return false;
    auto* link=art->createLink(nullptr,PxTransform(PxIdentity));
    auto* body=physics.createRigidDynamic(PxTransform(PxVec3(.8f,0,0)));
    auto* shape=physics.createShape(PxSphereGeometry(.5f),*material);
    if(!link || !body || !shape || !body->attachShape(*shape) || !link->attachShape(*shape) ||
       !scene->addArticulation(*art) || !scene->addActor(*body)) return false;
    shape->release();
    errors.expectedCode=PxErrorCode::eINTERNAL_ERROR;
    errors.expectedError="contact partition";
    PxU32 state=0;
    bool ok=scene->simulate(1.f/60.f) && scene->fetchResults(true,&state);
    ok &= !errors.expectedError && state==PxU32(PxErrorCode::eINTERNAL_ERROR) &&
          link->getGlobalPose().p.isZero() && link->getLinearVelocity().isZero() &&
          body->getGlobalPose().p==PxVec3(.8f,0,0) && body->getLinearVelocity().isZero();
    errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
    errors.expectedError=nullptr;
    body->release();
    art->release();
    material->release();
    scene->release();
    return ok;
}
#endif
static bool sleep(PxPhysics& physics,DeviceContext& context,bool tgs,FILE* trace)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.gravity=PxVec3(0);
    desc.filterShader=filter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene) return false;
    auto* art=physics.createArticulationReducedCoordinate();
    if(!art) return false;
    auto* root=art->createLink(nullptr,PxTransform(PxIdentity));
    if(!root) return false;
    auto* tip=art->createLink(root,PxTransform(PxVec3(1,0,0)));
    if(!tip) return false;
    tip->getInboundJoint()->setJointType(PxArticulationJointType::eFIX);
    tip->getInboundJoint()->setParentPose(PxTransform(PxVec3(1,0,0)));
    if(!scene->addArticulation(*art) || art->getDofs()) return false;
    art->setWakeCounter(.03125f);
    bool ok=true;
    for(unsigned frame=0;frame<10;++frame)
    {
        if(frame==5) { art->wakeUp(); tip->addForce(PxVec3(1,0,0),PxForceMode::eIMPULSE); }
        scene->simulate(1.f/60.f);
        PxU32 error=0;
        if(!scene->fetchResults(true,&error) || error) { ok=false; break; }
        const float data[]={art->getWakeCounter(),art->isSleeping()?1.f:0.f,root->getGlobalPose().p.x,
                            tip->getGlobalPose().p.x,root->getLinearVelocity().x,tip->getLinearVelocity().x};
        if(std::fprintf(trace,"idle %u %u 0",unsigned(tgs),frame)<0) ok=false;
        for(float value:data) if(std::fprintf(trace," %.9g",double(value))<0) ok=false;
        if(std::fputc('\n',trace)==EOF) ok=false;
        if((frame==4 && !art->isSleeping()) || (frame==9 && (art->isSleeping() || !(data[2]>0)))) ok=false;
    }
    art->release();
    scene->release();
    std::printf("public articulation zero DOF sleep %d %s\n",int(tgs),ok?"passed":"FAILED");
    return ok;
}
static bool test(PxPhysics& physics,DeviceContext& context,FILE* trace)
{
    bool ok=true;
    for(unsigned mode:{0u,1u,2u,3u,5u,7u})
        if(!run(physics,context,mode,trace)) { ok=false; break; }
    for(bool tgs:{false,true}) ok &= sleep(physics,context,tgs,trace);
    return ok;
}
}
