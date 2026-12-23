// SPDX-License-Identifier: Apache-2.0
#pragma once
// Check the post-integration query tree independently of the solver trace.
// The expected ray is evaluated against the public actor and local shape
// pose, not the transform cache that feeds the scene-query pruner.
static bool integratedQueries(PxPhysics& physics,DeviceContext& context,FILE* trace,PxSolverType::Enum solver)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=filter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=solver;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene) return false;
    auto* material=physics.createMaterial(0,0,0);
    auto* actor=physics.createRigidDynamic(PxTransform(PxVec3(0,1,0)));
    actor->setCMassLocalPose(PxTransform(PxVec3(0.25f,-0.5f,0),PxQuat(0.2f,PxVec3(0,1,0))));
    actor->setAngularDamping(0);
    actor->setLinearVelocity(PxVec3(0.25f,0,-0.5f));
    actor->setAngularVelocity(PxVec3(0.25f,0.5f,-0.25f));
    PxVec3 corners[8];
    for(unsigned i=0;i<8;++i) corners[i]=PxVec3(i&1 ? 0.5f : -0.5f,i&2 ? 0.4f : -0.4f,i&4 ? 0.3f : -0.3f);
    auto* hull=cookHull(physics,corners,8);
    corners[7].y=0.6f;
    auto* replacement=cookHull(physics,corners,8);
    bool ok=hull && replacement;
    PxShape* items[6]={};
    auto attach=[&](unsigned i,const PxGeometry& g,bool queryOnly=false) {
        auto* s=physics.createShape(g,*material,true);
        if(!s) { ok=false; return; }
        if(queryOnly) s->setFlag(PxShapeFlag::eSIMULATION_SHAPE,false);
        s->setLocalPose(PxTransform(PxVec3(float(i)*3-7.5f,0,0),PxQuat(0.3f,PxVec3(0,0,1))));
        ok &= actor->attachShape(*s);
        items[i]=s;
    };
    const PxMeshScale scale(PxVec3(1.25f,0.75f,1),PxQuat(0.45f,PxVec3(0,0,1)));
    if(ok) {
        attach(0,PxSphereGeometry(0.25f));
        attach(1,PxBoxGeometry(0.25f,0.5f,0.75f));
        attach(2,PxCapsuleGeometry(0.3f,0.5f));
        attach(3,PxConvexMeshGeometry(hull,scale));
        attach(4,PxConvexMeshGeometry(hull));
        attach(5,PxSphereGeometry(0.5f),true);
        ok &= scene->addActor(*actor);
    }
    unsigned hits=0;
    float worst=0;
    std::vector<PxRigidDynamic*> extra;
    for(unsigned f=0;f<20 && ok;++f) {
        if(f==2) items[1]->setLocalPose(PxTransform(PxVec3(-4.25f,1,0),PxQuat(-0.4f,PxVec3(1,0,0))));
        if(f==3) items[0]->setGeometry(PxSphereGeometry(0.625f));
        if(f==4) items[3]->setGeometry(PxConvexMeshGeometry(replacement,scale));
        if(f==5) {
            auto* shared=physics.createShape(PxConvexMeshGeometry(replacement),*material);
            for(unsigned i=0;i<131;++i) {
                auto* b=physics.createRigidDynamic(PxTransform(PxVec3(0,0,10.f+3.f*float(i))));
                b->setLinearVelocity(PxVec3(1,0,0));
                ok &= b->attachShape(*shared) && scene->addActor(*b);
                extra.push_back(b);
            }
            shared->release();
        }
        if(f==7) {
            for(auto* b:extra) b->release();
            extra.clear();
            actor->detachShape(*items[4]);
            items[4]->release();
            attach(4,PxCapsuleGeometry(0.4f,0.25f));
        }
        if(f==8) actor->setGlobalPose(PxTransform(PxVec3(2,-1,1),PxQuat(0.125f,PxVec3(0,0,1))));
        if(f==9) actor->setCMassLocalPose(PxTransform(PxVec3(-0.5f,0,0),PxQuat(0.25f,PxVec3(1,0,0))));
        if(f==10) items[3]->setGeometry(PxConvexMeshGeometry(hull,scale));
        if(f==11) actor->putToSleep();
        if(f==12) items[5]->setLocalPose(PxTransform(PxVec3(8.5f,0.25f,0)));
        if(f==13) actor->setLinearVelocity(PxVec3(-1,0,0));
        if(f==15) items[2]->setFlag(PxShapeFlag::eSCENE_QUERY_SHAPE,false);
        if(f==17) items[2]->setFlag(PxShapeFlag::eSCENE_QUERY_SHAPE,true);
        if(f==18) scene->shiftOrigin(PxVec3(1,-0.5f,2));
        PxU32 error=0;
        if(!ok || !scene->simulate(1.f/64) || !scene->fetchResults(true,&error) || error) { ok=false; break; }
        for(unsigned i=0;i<6 && ok;++i) {
            const auto pose=actor->getGlobalPose()*items[i]->getLocalPose();
            const PxVec3 direction(0,-1,0),origin=pose.p-direction*2;
            PxRaycastBuffer hit;
            const bool present=scene->raycast(origin,direction,4,hit);
            const bool visible=i!=2 || f<15 || f>=17;
            if(present!=visible || (visible && (!hit.hasBlock || hit.block.actor!=actor || hit.block.shape!=items[i]))) {
                std::fprintf(stderr,"Integrated shape query failed at %u/%u (visible=%d hit=%d)\n",f,i,int(visible),int(present));
                ok=false;
                break;
            }
            if(visible) {
                PxGeomRaycastHit expected;
                if(PxGeometryQuery::raycast(origin,direction,items[i]->getGeometry(),pose,4,PxHitFlag::eDEFAULT,1,&expected)!=1) {
                    ok=false;
                    break;
                }
                const float diff=PxAbs(expected.distance-hit.block.distance);
                if(!PxIsFinite(diff) || diff>0.00001f) {
                    std::fprintf(stderr,"Integrated shape distance at %u/%u got %.9g expected %.9g\n",f,i,hit.block.distance,expected.distance);
                    ok=false;
                }
                worst=PxMax(worst,diff);
                ++hits;
            }
            std::fprintf(trace,"q %u %u %u %u %.9g\n",unsigned(solver),f,i,unsigned(visible),visible ? hit.block.distance : 0.f);
        }
    }
    for(auto* b:extra) b->release();
    for(auto* s:items) if(s) s->release();
    actor->release();
    if(hull) hull->release();
    if(replacement) replacement->release();
    material->release();
    scene->release();
    std::printf("Integrated shape queries: %u hits, max distance error %.9g\n",hits,worst);
    return ok && hits==118;
}
