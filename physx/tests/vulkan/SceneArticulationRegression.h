// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>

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
    PxRigidStatic* support=nullptr;
    if(mode&64)
    {
        // A separate contact island shares the command buffer and the
        // global iteration counts. It cannot change any tree's motion.
        rigid=physics.createRigidDynamic(PxTransform(PxVec3(12,1,0)));
        support=physics.createRigidStatic(PxTransform(PxVec3(12,.55f,0)));
        auto* sphere=physics.createShape(PxSphereGeometry(.21f),*material);
        auto* box=physics.createShape(PxBoxGeometry(1,.25f,1),*material);
        if(!rigid || !support || !sphere || !box || !rigid->attachShape(*sphere) ||
           !support->attachShape(*box) || !scene->addActor(*support) || !scene->addActor(*rigid)) return false;
        rigid->setSolverIterationCounts(mode&2?6:4,mode&2?3:2);
        sphere->release();
        box->release();
    }
    else if(mode&2)
    {
        rigid=physics.createRigidDynamic(PxTransform(PxVec3(12,1,0)));
        auto* box=physics.createShape(PxBoxGeometry(.1f,.2f,.3f),*material);
        if(!rigid || !box || !rigid->attachShape(*box) || !scene->addActor(*rigid)) return false;
        rigid->setSolverIterationCounts(6,3);
        box->release();
    }
    const bool coupled=(mode&8)!=0;
    PxArticulationFixedTendon* fixed=nullptr;
    PxArticulationTendonJoint* branch=nullptr;
    PxArticulationSpatialTendon* spatial=nullptr;
    PxArticulationAttachment* tip=nullptr;
    PxArticulationMimicJoint* edited=nullptr;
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
            if(i==3 && !coupled) { j->setJointType(Type::eFIX); continue; }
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
        if(coupled)
        {
            const auto& a=*links[t][1]->getInboundJoint();
            const auto& b=*links[t][2]->getInboundJoint();
            const auto& c=*links[t][3]->getInboundJoint();
            // Siblings on a floating base, a descendant and its ancestor,
            // and two axes of one spherical joint. Additional rows reuse
            // the preceding impulses along a partly shared path.
            if(!t)
            {
                edited=art->createMimicJoint(a,Axis::eSWING2,b,Axis::eY,-1.25f,.015f);
                if(!edited) return false;
            }
            if(t==1 && !art->createMimicJoint(c,Axis::eY,a,Axis::eSWING2,.5f,-.01f,8.f,.7f)) return false;
            if(t==2 && !art->createMimicJoint(a,Axis::eTWIST,a,Axis::eSWING1,-.75f,.005f)) return false;
            if(t && !art->createMimicJoint(b,Axis::eY,c,Axis::eY,-.8f,.002f,15.f,1.f)) return false;
        }
        if(mode&16)
        {
            // A routed cable across branches, a direct parent-child
            // constraint, then a fork on a spherical chain.
            auto* cable=art->createSpatialTendon();
            if(!cable) return false;
            cable->setStiffness(25.f);
            cable->setLimitStiffness(12.f);
            cable->setDamping(1.25f);
            cable->setOffset(.03125f);
            auto* root=cable->createAttachment(nullptr,.75f,PxVec3(.25f,.125f,0),links[t][t==1?1:2]);
            if(!root) return false;
            auto* guide=t==1?root:cable->createAttachment(root,.875f,PxVec3(-.125f,.25f,.125f),links[t][1]);
            if(!guide) return false;
            auto* end=cable->createAttachment(guide,1.125f,PxVec3(.125f,-.125f,0),links[t][3]);
            if(!end) return false;
            end->setRestLength(t==1?1.25f:1.875f);
            end->setLimitParameters(t==1?PxArticulationTendonLimit{1.4f,1.6f}:PxArticulationTendonLimit{1.5f,1.75f});
            if(!t) { spatial=cable; tip=end; }
            if(t==2)
            {
                auto* other=cable->createAttachment(guide,.625f,PxVec3(.25f,-.25f,.125f),links[t][0]);
                if(!other) return false;
                other->setRestLength(1.125f);
                other->setLimitParameters({.875f,1.f});
            }
        }
        if(mode&32)
        {
            auto* tendon=art->createFixedTendon();
            if(!tendon) return false;
            tendon->setStiffness(26.f);
            tendon->setDamping(1.375f);
            tendon->setLimitStiffness(32.f);
            tendon->setRestLength(.0078125f);
            tendon->setOffset(t==1?-.03125f:.03125f);
            tendon->setLimitParameters({-.015625f,.015625f});
            // Include a dummy root coefficient as in SnippetFixedTendon.
            // Different axes, signed coefficients and a non-reciprocal
            // gain distinguish the coordinate sum from the reaction.
            auto* root=tendon->createTendonJoint(nullptr,Axis::eSWING2,42.f,1.f/42.f,links[t][0]);
            if(!root) return false;
            auto* hinge=tendon->createTendonJoint(root,Axis::eSWING2,1.25f,.8f,links[t][1]);
            if(!hinge) return false;
            if(t!=1)
            {
                auto* slider=tendon->createTendonJoint(root,Axis::eY,-.75f,-1.5f,links[t][2]);
                if(!slider) return false;
                if(!t) { fixed=tendon; branch=slider; }
            }
            if(coupled && !tendon->createTendonJoint(hinge,Axis::eY,2.f,.5f,links[t][3])) return false;
            if(coupled && t==1)
            {
                // A second tendon starts below the articulation root and
                // reads the joint velocity changed by the preceding row.
                auto* nested=art->createFixedTendon();
                if(!nested) return false;
                nested->setStiffness(9.f);
                nested->setDamping(.625f);
                nested->setRestLength(.0625f);
                auto* start=nested->createTendonJoint(nullptr,Axis::eSWING2,1,1,links[t][1]);
                if(!start || !nested->createTendonJoint(start,Axis::eY,1,1,links[t][3])) return false;
            }
        }
        if(!scene->addArticulation(*art)) return false;
        cache[t]=art->createCache();
        if(!cache[t] || art->getDofs()!=(t==2?4u:2u)+unsigned(coupled)) return false;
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
        if(fixed && frame==7)
        {
            fixed->setOffset(-.046875f);
            fixed->setRestLength(.015625f);
            fixed->setLimitParameters({-.025f,.0125f});
            fixed->setStiffness(38.f);
            fixed->setLimitStiffness(16.f);
            fixed->setDamping(2.25f);
            branch->setCoefficient(Axis::eY,.625f,1.75f);
        }
        if(spatial && frame==5)
        {
            spatial->setOffset(-.0625f);
            spatial->setDamping(2.5f);
            spatial->setStiffness(40.f);
            spatial->setLimitStiffness(18.f);
            tip->setCoefficient(.75f);
            tip->setRestLength(1.5f);
            tip->setLimitParameters({1.625f,1.75f});
            tip->setRelativeOffset(PxVec3(0,-.25f,.125f));
        }
        if(edited && frame==5)
        {
            edited->setOffset(-.0075f);
            edited->setGearRatio(.625f);
            edited->setNaturalFrequency(12.f);
            edited->setDampingRatio(.5f);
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
        if(support)
        {
            const auto pose=rigid->getGlobalPose();
            const auto v=rigid->getLinearVelocity(),w=rigid->getAngularVelocity();
            if(!pose.isValid() || !v.isFinite() || !w.isFinite() || pose.p.y<.99f || pose.p.y>1.05f) ok=false;
            if(std::fprintf(trace,"support %u %u 0",mode,frame)<0) ok=false;
            for(float value:{pose.p.x,pose.p.y,pose.p.z,pose.q.x,pose.q.y,pose.q.z,pose.q.w,v.x,v.y,v.z,w.x,w.y,w.z})
                if(std::fprintf(trace," %.9g",double(value))<0) ok=false;
            if(std::fputc('\n',trace)==EOF) ok=false;
        }
    }
    for(unsigned t=0;t<trees;++t)
    {
        cache[t]->release();
        arts[t]->release();
    }
    if(rigid) rigid->release();
    if(support) support->release();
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
// Two independent sliders on a fixed root. With gravity, damping and
// initial constraint error zero, lambda=-(vA+g*vB)/(1/mA+g*g/mB).
// Check the projection independently of either implementation's trace.
static bool projection(PxPhysics& physics,DeviceContext& context,bool tgs,bool explicitVelocity)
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
    using Axis=PxArticulationAxis;
    constexpr unsigned count=67;
    PxArticulationReducedCoordinate* trees[count]={};
    PxArticulationJointReducedCoordinate* joints[count][2]={};
    bool ok=true;
    for(unsigned i=0;i<count && ok;++i)
    {
        auto* tree=trees[i]=physics.createArticulationReducedCoordinate();
        if(!tree) { ok=false; break; }
        tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,true);
        auto* root=tree->createLink(nullptr,PxTransform(PxIdentity));
        if(!root) { ok=false; break; }
        for(unsigned k=0;k<2;++k)
        {
            auto* child=tree->createLink(root,PxTransform(PxIdentity));
            if(!child) { ok=false; break; }
            child->setMass(k?4.f:2.f);
            child->setLinearDamping(0);
            child->setAngularDamping(0);
            auto* j=joints[i][k]=child->getInboundJoint();
            j->setJointType(PxArticulationJointType::ePRISMATIC);
            j->setMotion(Axis::eX,PxArticulationMotion::eFREE);
            j->setJointVelocity(Axis::eX,k?0.f:1.f);
        }
        if(!ok) break;
        if(i%5 && !tree->createMimicJoint(*joints[i][0],Axis::eX,*joints[i][1],Axis::eX,i%2?2.f:-2.f,0))
        { ok=false; break; }
        ok=scene->addArticulation(*tree);
    }
    float worst=0;
    unsigned restored=0;
    for(unsigned frame=0;frame<5 && ok;++frame)
    {
        // Exercise compaction, reactivation and empty ranges between rows.
        if(frame==1) for(unsigned i=0;i<count;i+=3) trees[i]->putToSleep();
        if(frame==3)
        {
            for(unsigned i=0;i<count;i+=3)
            {
                trees[i]->wakeUp();
                if(!explicitVelocity) continue;
                // Independent control: request the velocity upload explicitly.
                auto* cache=trees[i]->createCache();
                if(!cache) { ok=false; break; }
                cache->jointVelocity[0]=cache->jointVelocity[1]=0.f;
                trees[i]->applyCache(*cache,PxArticulationCacheFlag::eVELOCITY);
                cache->release();
            }
            if(!ok) break;
        }
        PxU32 state=0;
        if(!scene->simulate(1.f/64.f) || !scene->fetchResults(true,&state) || state) { ok=false; break; }
        for(unsigned i=0;i<count;++i)
        {
            const float g=i%2?2.f:-2.f;
            const float speed=frame && i%3==0?0.f:1.f;
            const float lambda=i%5?-speed/(.5f+g*g*.25f):0.f;
            const float va=joints[i][0]->getJointVelocity(Axis::eX);
            const float vb=joints[i][1]->getJointVelocity(Axis::eX);
            float error=PxMax(PxAbs(va-(speed+.5f*lambda)),PxAbs(vb-.25f*g*lambda));
#ifdef TEST_CUDA
            // Some upstream GPU builds restore pre-sleep velocities on wake.
            // Keep this case visible, and accept only that specific projection.
            if(!explicitVelocity && frame>=3 && i%3==0 && error>1.e-6f)
            {
                const float prior=i%5?-1.f/(.5f+g*g*.25f):0.f;
                error=PxMax(PxAbs(va-(1.f+.5f*prior)),PxAbs(vb-.25f*g*prior));
                ++restored;
            }
#endif
            if(!PxIsFinite(va) || !PxIsFinite(vb) || error>1.e-6f)
            {
                std::printf("projection failure frame %u tree %u speeds %.9g %.9g\n",frame,i,double(va),double(vb));
                ok=false;
                break;
            }
            worst=PxMax(worst,error);
        }
    }
    for(auto* tree:trees) if(tree) tree->release();
    scene->release();
    std::printf("Mimic projection %s %s 67 trees max error %.9g, %u pre-sleep restorations %s\n",
                tgs?"TGS":"PGS",explicitVelocity?"cache":"wake",double(worst),restored,ok?"passed":"FAILED");
    return ok;
}
// Scalar check independent of the SDK traces. The fixed root carries
// two cables acting on independent sliders and a zero-length cable.
static bool springs(PxPhysics& physics,DeviceContext& context,bool tgs)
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
    auto* tree=physics.createArticulationReducedCoordinate();
    if(!tree) return false;
    tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,true);
    tree->setSolverIterationCounts(1,1);
    auto* root=tree->createLink(nullptr,PxTransform(PxIdentity));
    if(!root) return false;
    constexpr float dt=1.f/64.f;
    PxArticulationLink* children[3]={};
    for(unsigned k=0;k<3;++k)
    {
        const PxTransform start(PxVec3(k==2?0.f:1.f,0,0));
        auto* child=children[k]=tree->createLink(root,start);
        if(!child) return false;
        child->setMass(2.f);
        child->setLinearDamping(0);
        child->setAngularDamping(0);
        auto* j=child->getInboundJoint();
        j->setJointType(PxArticulationJointType::ePRISMATIC);
        j->setParentPose(start);
        j->setMotion(PxArticulationAxis::eX,PxArticulationMotion::eFREE);
        auto* cable=tree->createSpatialTendon();
        if(!cable) return false;
        cable->setStiffness(64.f);
        cable->setDamping(2.f);
        cable->setLimitStiffness(32.f);
        auto* a=cable->createAttachment(nullptr,1,PxVec3(0),root);
        if(!a) return false;
        auto* b=cable->createAttachment(a,1,PxVec3(0),child);
        if(!b) return false;
        b->setRestLength(k?1.25f:.75f);
        b->setLimitParameters(k?PxArticulationTendonLimit{1.125f,2.f}:PxArticulationTendonLimit{0,.875f});
    }
    if(!scene->addArticulation(*tree)) return false;
    scene->simulate(dt);
    PxU32 error=0;
    bool ok=scene->fetchResults(true,&error) && !error;
    double worst=0;
    for(unsigned k=0;k<3 && ok;++k)
    {
        double x=k==2?0:1,v=0;
        const double a=dt*(dt*64+2),b=dt*(dt*32+2);
        const double r=1/(1+a/2),l=1/(1+b/2);
        double rest=0,stop=0;
        for(unsigned it=0;it<2 && k<2;++it)
        {
            const double length=tgs?x:1;
            rest=rest*(tgs?1:1-r)+r*(64*dt*(length-(k?1.25:.75))+a*v);
            stop=stop*(tgs?1:1-l)+l*32*dt*(length-(k?1.125:.875));
            v=-(rest+stop)/2;
            if(!it) x+=dt*v;
        }
        const double pos=children[k]->getGlobalPose().p.x,speed=children[k]->getLinearVelocity().x;
        worst=PxMax(worst,PxMax(std::abs(x-pos),std::abs(v-speed)));
        if(!std::isfinite(pos) || !std::isfinite(speed) || worst>2.e-7)
        {
            std::printf("Slider %u expected %.9g %.9g got %.9g %.9g\n",k,x,v,pos,speed);
            ok=false;
        }
    }
    tree->release();
    scene->release();
    std::printf("Spatial springs %s max error %.9g %s\n",tgs?"TGS":"PGS",worst,ok?"passed":"FAILED");
    return ok;
}
// Two independent, unit-axis sliders on a fixed base. Explicitly compute
// the scalar spring recurrence, averaging over the two joint axes and
// applying the user-supplied gains independently of length coefficients.
static bool fixedSprings(PxPhysics& physics,DeviceContext& context,bool tgs)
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
    constexpr unsigned count=67;
    constexpr float dt=1.f/64;
    constexpr double mass[]={2,4},coefficient[]={2,-1},gain[]={.5,-1.5};
    PxArticulationReducedCoordinate* trees[count]={};
    PxArticulationJointReducedCoordinate* joints[count][2]={};
    for(unsigned i=0;i<count;++i)
    {
        auto* art=trees[i]=physics.createArticulationReducedCoordinate();
        if(!art) return false;
        art->setArticulationFlag(PxArticulationFlag::eFIX_BASE,true);
        art->setSolverIterationCounts(1,1);
        art->setSleepThreshold(0); // compare all oscillations, including the damped tail
        auto* root=art->createLink(nullptr,PxTransform(PxIdentity));
        if(!root) return false;
        PxArticulationLink* sliders[2];
        for(unsigned j=0;j<2;++j)
        {
            auto* link=sliders[j]=art->createLink(root,PxTransform(PxIdentity));
            if(!link) return false;
            link->setMass(float(mass[j]));
            link->setLinearDamping(0);
            link->setAngularDamping(0);
            auto* joint=joints[i][j]=link->getInboundJoint();
            joint->setJointType(PxArticulationJointType::ePRISMATIC);
            joint->setMotion(PxArticulationAxis::eX,PxArticulationMotion::eFREE);
        }
        if(i%5)
        {
            auto* cable=art->createFixedTendon();
            if(!cable) return false;
            cable->setStiffness(64);
            cable->setDamping(2);
            cable->setLimitStiffness(32);
            cable->setLimitParameters({-.125f,.125f});
            cable->setOffset(i%2?.25f:-.25f);
            auto* anchor=cable->createTendonJoint(nullptr,PxArticulationAxis::eX,42,1.f/42,root);
            if(!anchor) return false;
            for(unsigned j=0;j<2;++j)
                if(!cable->createTendonJoint(anchor,PxArticulationAxis::eX,float(coefficient[j]),
                                            float(gain[j]),sliders[j])) return false;
        }
        if(!scene->addArticulation(*art)) return false;
    }
    double x[count][2]={},v[count][2]={},worst=0;
    bool ok=true;
    for(unsigned frame=0;frame<256 && ok;++frame)
    {
        scene->simulate(dt);
        PxU32 error=0;
        if(!scene->fetchResults(true,&error) || error) { ok=false; break; }
        for(unsigned i=0;i<count && ok;++i)
        {
            double applied[2]={},bound[2]={};
            const double q=2*x[i][0]-x[i][1];
            for(unsigned it=0;it<2 && i%5;++it)
            {
                const double length=(tgs?2*x[i][0]-x[i][1]:q)+(i%2?.25:-.25);
                const double speed=2*v[i][0]-v[i][1];
                const double limit=length>.125?length-.125:length<-.125?length+.125:0;
                for(unsigned j=0;j<2;++j)
                {
                    const double a=dt*(64*dt+2),b=dt*(32*dt+2);
                    const double r=1/(1+a/mass[j]),l=1/(1+b/mass[j]);
                    const double force=applied[j]*(tgs?1:1-r)-.5*gain[j]*r*(64*dt*length+a*speed);
                    const double stop=bound[j]*(tgs?1:1-l)-.5*gain[j]*l*32*dt*limit;
                    v[i][j]+=(force-applied[j]+stop-bound[j])/mass[j];
                    if(!it) x[i][j]+=dt*v[i][j];
                    applied[j]=force;
                    bound[j]=stop;
                }
            }
            for(unsigned j=0;j<2;++j)
            {
                const double pos=joints[i][j]->getJointPosition(PxArticulationAxis::eX);
                const double vel=joints[i][j]->getJointVelocity(PxArticulationAxis::eX);
                worst=PxMax(worst,PxMax(std::abs(x[i][j]-pos),std::abs(v[i][j]-vel)));
                if(!std::isfinite(pos) || !std::isfinite(vel) || worst>(frame<8?3.e-7:8.e-7))
                {
                    std::printf("Fixed slider frame %u tree %u joint %u expected %.9g %.9g got %.9g %.9g\n",
                                frame,i,j,x[i][j],v[i][j],pos,vel);
                    ok=false;
                }
            }
        }
    }
    for(auto* tree:trees) tree->release();
    scene->release();
    std::printf("Fixed springs %s 67 trees 256 frames max error %.9g %s\n",tgs?"TGS":"PGS",worst,ok?"passed":"FAILED");
    return ok;
}
static bool test(PxPhysics& physics,DeviceContext& context,FILE* trace)
{
    bool ok=true;
    for(unsigned features=0;features<64 && ok;features+=8)
        for(unsigned solver:{0u,1u,2u,3u,5u,7u})
            if(!run(physics,context,features|solver,trace)) { ok=false; break; }
    for(unsigned solver:{0u,1u,2u,3u,5u,7u})
        if(!run(physics,context,120u|solver,trace)) { ok=false; break; }
    for(bool tgs:{false,true})
        for(bool explicitVelocity:{false,true}) ok &= projection(physics,context,tgs,explicitVelocity);
    for(bool tgs:{false,true}) ok &= fixedSprings(physics,context,tgs);
    for(bool tgs:{false,true}) ok &= springs(physics,context,tgs);
    for(bool tgs:{false,true}) ok &= sleep(physics,context,tgs,trace);
    return ok;
}
}
