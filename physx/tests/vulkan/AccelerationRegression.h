// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace accelerations {
static bool test(PxPhysics& physics,DeviceContext& context,FILE* trace,unsigned mode,PxSolverType::Enum solver)
{
    const bool enabled=mode!=0;
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.gravity=PxVec3(0,-8.f,0);
    desc.filterShader=filter;
    auto* workers=mode==4 ? PxDefaultCpuDispatcherCreate(3) : nullptr;
    if(mode==4 && !workers) return false;
    desc.cpuDispatcher=workers ? static_cast<PxCpuDispatcher*>(workers) : &dispatcher;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    if(enabled) desc.flags|=PxSceneFlag::eENABLE_BODY_ACCELERATIONS;
    if(mode==2) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    desc.solverType=solver;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene) { if(workers) workers->release(); return false; }
    auto* material=physics.createMaterial(0,0,0);
    auto* ground=physics.createRigidStatic(PxTransform(PxVec3(0,-0.5f,0)));
    auto* slab=physics.createShape(PxBoxGeometry(4,0.5f,4),*material);
    bool ok=ground->attachShape(*slab) && scene->addActor(*ground);
    slab->release();
    const unsigned capacity=mode==3 ? 1 : (mode==5 || !enabled) ? 8 : 513;
    unsigned n=mode==4 ? 8 : capacity;
    std::vector<PxRigidDynamic*> bodies(capacity);
    std::vector<PxVec3> before(capacity),spin(capacity);
    auto add=[&](unsigned i) {
        auto* b=physics.createRigidDynamic(PxTransform(PxVec3(2.f*float(i)-4.f,i==2 ? 0.5f : 10.f,0)));
        bodies[i]=b;
        auto* sphere=physics.createShape(PxSphereGeometry(0.5f),*material);
        ok &= b->attachShape(*sphere);
        sphere->release();
        b->setAngularDamping(0);
        if(i==1) b->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        if(i==3) b->setRigidBodyFlag(PxRigidBodyFlag::eRETAIN_ACCELERATIONS,true);
        if(i==4) {
            b->setRigidDynamicLockFlags(PxRigidDynamicLockFlag::eLOCK_LINEAR_Y|PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z);
            b->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);
        }
        if(mode==4 && i>=8) {
            b->setMass(2.f);
            b->setMassSpaceInertiaTensor(PxVec3(2.f));
        }
        if(i==6) {
            b->setLinearDamping(0.5f);
            b->setAngularDamping(0.5f);
            b->setMaxLinearVelocity(3.f);
        }
        if(i!=1) {
            b->setLinearVelocity(i==2 ? PxVec3(0,-2,0) : PxVec3(0.25f,0,0));
            b->setAngularVelocity(PxVec3(0,0,0.5f));
        }
        ok &= scene->addActor(*b);
    };
    for(unsigned i=0;i<n;i++) add(i);
    float peak=0;
    unsigned failures=0;
    for(unsigned f=0;f<12 && ok;f++) {
        const float dt=(f%3==1 || f==3) ? 1.f/128 : 1.f/64;
        if(mode==4 && f==3) {
            for(unsigned i=n;i<capacity;i++) add(i);
            n=capacity;
        }
        if(mode==3) {
            if(f==1) bodies[0]->putToSleep();
            if(f==6) bodies[0]->wakeUp();
        } else {
            if(mode==5) {
                auto& b=*bodies[0];
                if(f%4==1) b.setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
                if(f%4==3) {
                    b.setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,false);
                    b.setLinearVelocity(PxVec3(0.5f,0,0));
                    b.setAngularVelocity(PxVec3(0,0,-0.5f));
                }
                if(b.getRigidBodyFlags()&PxRigidBodyFlag::eKINEMATIC)
                    b.setKinematicTarget(PxTransform(PxVec3(-4.f,10.f+float(f+1)/64.f,0)));
            }
            if(f==5) {
                // Move the last actor in the SDK's dense array, then recycle a node.
                bodies[7]->release();
                add(7);
            }
            bodies[1]->setKinematicTarget(PxTransform(PxVec3(-2.f,10.f+float(f+1)/64.f,0)));
            if(f==2) bodies[5]->putToSleep();
            if(f==6) bodies[5]->wakeUp();
            if(f==4 && mode!=5) {
                bodies[0]->setLinearVelocity(PxVec3(-0.125f,1,0));
                bodies[0]->setAngularVelocity(PxVec3(0,0,-0.25f));
            }
            if(f==7) {
                bodies[3]->clearForce();
                bodies[3]->clearTorque();
            }
        }
        for(unsigned i=0;i<n;i++) {
            auto& b=*bodies[i];
            if(mode!=3 && !(b.getRigidBodyFlags()&PxRigidBodyFlag::eKINEMATIC) && i!=2 && i!=5 &&
               (i==3 ? f==0 : (i+f)%4==0)) {
                const auto type=i==3 ? PxForceMode::eACCELERATION : PxForceMode::Enum((f+i/4)%4);
                b.addForce(PxVec3(1.f+float(i%3),2,-1),type);
                b.addTorque(mode==4 && i>=8 ? PxVec3(0.25f,0.5f,-0.125f) : PxVec3(0,0,0.25f),type);
            }
            before[i]=b.getLinearVelocity();
            spin[i]=b.getAngularVelocity();
            if(mode==5 && i==0 && f%4==1) {
                // NpScene computes kinematic deltas against its own velocity
                // history. GPU dynamics does not update this history. It is
                // seeded at insertion and updated by the explicit setters.
                before[i]=PxVec3(f==1 ? 0.25f : 0.5f,0,0);
                spin[i]=PxVec3(0,0,f==1 ? 0.5f : -0.5f);
            }
        }
        PxU32 error=0;
        ok &= scene->simulate(dt) && scene->fetchResults(true,&error) && !error;
        for(unsigned i=0;i<n && ok;i++) {
            auto& b=*bodies[i];
            const PxVec3 linear=b.getLinearVelocity(),angular=b.getAngularVelocity();
            const PxVec3 a=b.getLinearAcceleration(),w=b.getAngularAcceleration();
            PxVec3 expected=enabled ? (linear-before[i])/dt : PxVec3(0);
            const PxVec3 alpha=enabled ? (angular-spin[i])/dt : PxVec3(0);
            // Sc deactivates after solve. The last device step includes
            // gravity, then the next active solve sees the velocity reset.
            // With all dynamics asleep CUDA retains the last report.
            if(enabled && mode!=3 && i==5 && f==2) expected=desc.gravity;
            if(enabled && mode!=3 && i==5 && f==3) expected=-desc.gravity*2.f;
            if(mode==3 && f>=1 && f<6) expected=desc.gravity;
            const bool asleep=(mode==3 && f>=1 && f<6) || (i==5 && f>=2 && f<6);
            if(b.isSleeping()!=asleep) ++failures;
            float delta=PxMax((a-expected).abs().maxElement(),(w-alpha).abs().maxElement());
            peak=PxMax(peak,delta);
            if(!a.isFinite() || !w.isFinite() || a!=b.getLinearAcceleration() || w!=b.getAngularAcceleration() ||
               !linear.isFinite() || !angular.isFinite() || delta!=0.f) {
                if(++failures<6) std::fprintf(stderr,"Accel %u/%u/%u got %.7g %.7g %.7g %.7g expected %.7g %.7g %.7g %.7g\n",
                    mode,f,i,a.x,a.y,a.z,w.z,expected.x,expected.y,expected.z,alpha.z);
            }
            std::fprintf(trace,"%c %u %u %u %u",solver==PxSolverType::ePGS ? 'A' : 'a',mode,f,i,unsigned(b.isSleeping()));
            for(auto v : {a,w,linear,angular}) std::fprintf(trace," %.9g %.9g %.9g",v.x,v.y,v.z);
            std::fprintf(trace,"\n");
        }
    }
    std::fflush(trace);
    std::printf("Acceleration mode %u, max delta %.9g, failures %u\n",mode,peak,failures);
    for(auto* b:bodies) if(b) b->release();
    ground->release();
    material->release();
    scene->release();
    if(workers) workers->release();
    return ok && !failures;
}
}
