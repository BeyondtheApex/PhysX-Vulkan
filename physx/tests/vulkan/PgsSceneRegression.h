// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace pgsscene {
enum Mode { Free, Impact, Slide, Every, Stack, Spring, Acceleration, PositionOnly, Split, Box, Count };

static bool test(PxPhysics& physics,DeviceContext& context,FILE* trace,Mode mode)
{
    Dispatcher dispatcher;
    ContactLog events;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=notifyContacts;
    desc.simulationEventCallback=&events;
    desc.gravity=PxVec3(0,-8,0);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    if(mode==Every) desc.flags|=PxSceneFlag::eENABLE_FRICTION_EVERY_ITERATION;
    if(mode==Split) desc.gpuMaxNumPartitions=1;
    // Exercise default scene selection, including getSolverType().
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene) return false;
    bool ok=scene->getSolverType()==PxSolverType::ePGS && (scene->getFlags()&PxSceneFlag::eENABLE_GPU_DYNAMICS);
    auto* material=physics.createMaterial(0.75f,0.5f,mode==Impact ? 0.5f : 0.f);
    if(mode==Spring || mode==Acceleration) {
        material->setRestitution(-256);
        material->setDamping(16);
        if(mode==Acceleration) material->setFlag(PxMaterialFlag::eCOMPLIANT_ACCELERATION_SPRING,true);
    }
    auto* floor=physics.createRigidStatic(PxTransform(PxVec3(0,-0.5f,0)));
    auto* slab=physics.createShape(PxBoxGeometry(8,0.5f,8),*material);
    ok &= floor->attachShape(*slab) && scene->addActor(*floor);
    slab->release();
    const unsigned count=mode==Stack || mode==Split ? 5 : 1;
    auto* shape=mode==Box ? physics.createShape(PxBoxGeometry(0.5f,0.5f,0.5f),*material)
                          : physics.createShape(PxSphereGeometry(0.5f),*material);
    PxRigidDynamic* bodies[5]={};
    for(unsigned i=0;i<count;++i) {
        auto* b=bodies[i]=physics.createRigidDynamic(PxTransform(PxVec3(0,mode==Free ? 3.f : 0.4921875f+i,0)));
        ok &= b->attachShape(*shape);
        b->setMass(2);
        b->setSleepThreshold(0);
        b->setSolverIterationCounts(7,mode==PositionOnly ? 0 : 3);
        if(mode==Impact) b->setLinearVelocity(PxVec3(0,-4,0));
        if(mode==Slide || mode==Every || mode==Box) b->setLinearVelocity(PxVec3(1,0,0.75f));
        if(mode==Free) {
            b->setMassSpaceInertiaTensor(PxVec3(1,2,3));
            b->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_GYROSCOPIC_FORCES,true);
            b->setRigidDynamicLockFlags(PxRigidDynamicLockFlag::eLOCK_LINEAR_Z|PxRigidDynamicLockFlag::eLOCK_ANGULAR_X);
            b->setLinearVelocity(PxVec3(1,0,2));
            b->setAngularVelocity(PxVec3(1,0.5f,-0.25f));
        }
        ok &= scene->addActor(*b);
    }
    float peak=0;
    for(unsigned frame=0;ok && frame<24;++frame) {
        events=ContactLog();
        if(mode==Box) events.expectedPoints=4;
        if(mode==Free) bodies[0]->addForce(PxVec3(2,0,1));
        scene->simulate(frame%3==1 ? 1.f/128 : 1.f/64);
        if(!scene->fetchResults(true)) { ok=false; break; }
        peak=PxMax(peak,events.impulse);
        for(unsigned i=0;i<count;++i) {
            auto* b=bodies[i];
            const auto pose=b->getGlobalPose();
            auto v=b->getLinearVelocity(),w=b->getAngularVelocity();
            ok &= events.valid && pose.isValid() && v.isFinite() && w.isFinite();
            if(mode==Free) ok &= v.z==0 && w.x==0 && pose.p.z==0 && v.x>1;
            if(!frame && mode==Impact) ok &= v.y>0;
            std::fprintf(trace,"p %u %u %u %u %u %u %u %u %u",unsigned(mode),frame,i,events.found,
                         events.persist,events.lost,events.points,events.anchors,unsigned(b->isSleeping()));
            for(auto u : {pose.p,pose.q.getImaginaryPart(),v,w})
                std::fprintf(trace," %.9g %.9g %.9g",double(u.x),double(u.y),double(u.z));
            std::fprintf(trace," %.9g %.9g %.9g %.9g\n",double(pose.q.w),double(events.impulse),
                         double(events.friction),double(events.tangent));
        }
    }
    if(mode!=Free) ok &= peak>0;
    for(unsigned i=0;i<count;++i) bodies[i]->release();
    shape->release();
    floor->release();
    material->release();
    scene->release();
    std::printf("PGS scene %u peak %.9g: %s\n",unsigned(mode),double(peak),ok ? "PASS" : "FAIL");
    return ok;
}
}
