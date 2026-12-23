// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace d6scene {
enum Kind { Fixed, Free, Locked, Break, LinearDrive, VelocityDrive, TwistDrive, SwingDrive, Slerp, SlerpVelocity,
            Distance, Asymmetric, LinearSoft, Twist, TwistExtended, Cone, Pyramid, Both, SingleY, SingleZ,
            DualY, DualZ, LockY, LockZ, Full, Count };
constexpr unsigned repeats=6, size=Count*repeats;

static void configure(PxD6Joint& j,Kind kind,unsigned rep,const PxTolerancesScale& scale)
{
    if(kind==Locked || kind==Break) {
        if(kind==Break) j.setBreakForce(1,PX_MAX_F32);
        return;
    }
    for(unsigned k=0;k<6;k++) j.setMotion(PxD6Axis::Enum(k),PxD6Motion::eFREE);
    auto limit=[&](PxD6Axis::Enum axis) { j.setMotion(axis,PxD6Motion::eLIMITED); };
    if(kind==LinearDrive || kind==VelocityDrive || kind==Full || (kind>=TwistDrive && kind<=SlerpVelocity)) {
        const bool velocity=kind==VelocityDrive || kind==SlerpVelocity;
        PxD6JointDrive drive(velocity ? 0.f : 16.f,4.f,rep%2 ? 1.f : 32.f,rep%2!=0);
        drive.flags|=PxD6JointDriveFlag::eOUTPUT_FORCE;
        if(rep%2) j.setConstraintFlag(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES,true);
        j.setDrivePosition(PxTransform(PxVec3(0.25f,-0.125f,0.0625f),PxQuat(0.25f,PxVec3(0,1,0))));
        j.setDriveVelocity(PxVec3(0.5f,0.125f,0),PxVec3(0.25f,-0.5f,0.125f));
        if(kind==LinearDrive || kind==VelocityDrive || kind==Full)
            for(unsigned k=0;k<3;k++) j.setDrive(PxD6Drive::Enum(k),drive);
        if(kind==TwistDrive || kind==Full) j.setDrive(PxD6Drive::eTWIST,drive);
        if(kind==SwingDrive || kind==Full) {
            j.setDrive(PxD6Drive::eSWING1,drive);
            j.setDrive(PxD6Drive::eSWING2,drive);
        }
        if(kind==Slerp || kind==SlerpVelocity) {
            j.setAngularDriveConfig(PxD6AngularDriveConfig::eSLERP);
            j.setDrive(PxD6Drive::eSLERP,drive);
        }
    }
    if((kind>=Distance && kind<=LinearSoft) || kind==Full) {
        for(unsigned k=0;k<3;k++) {
            auto axis=PxD6Axis::Enum(k);
            limit(axis);
            if(kind!=Distance) {
                PxJointLinearLimitPair lim(scale,-0.125f,0.0625f);
                if(kind==LinearSoft) { lim.stiffness=32; lim.damping=4; }
                else { lim.restitution=0.25f; lim.bounceThreshold=0.125f; }
                j.setLinearLimit(axis,lim);
            }
        }
        if(kind==Distance || kind==Full) j.setDistanceLimit(PxJointLinearLimit(0.25f));
    }
    if(kind==Twist || kind==TwistExtended || kind==Full) {
        limit(PxD6Axis::eTWIST);
        if(kind==TwistExtended) j.setConstraintFlag(PxConstraintFlag::eENABLE_EXTENDED_LIMITS,true);
        j.setTwistLimit(PxJointAngularLimitPair(-0.375f,0.25f));
    }
    if((kind>=Cone && kind<=DualZ) || kind==Full) {
        if(kind!=SingleZ && kind!=DualZ) limit(PxD6Axis::eSWING1);
        if(kind!=SingleY && kind!=DualY) limit(PxD6Axis::eSWING2);
        if(kind==SingleY) j.setMotion(PxD6Axis::eSWING2,PxD6Motion::eLOCKED);
        if(kind==SingleZ) j.setMotion(PxD6Axis::eSWING1,PxD6Motion::eLOCKED);
        if(kind!=Pyramid) j.setSwingLimit(PxJointLimitCone(0.25f,0.375f));
        if(kind==Pyramid || kind==Both || kind==Full || (rep%2 && (kind==SingleY || kind==SingleZ)))
            j.setPyramidSwingLimit(PxJointLimitPyramid(-0.5f,0.375f,-0.1875f,0.25f));
    }
    if(kind==LockY || kind==LockZ)
        j.setMotion(kind==LockY ? PxD6Axis::eSWING1 : PxD6Axis::eSWING2,PxD6Motion::eLOCKED);
}

struct Events final : ContactLog
{
    PxJoint* joints[size]={};
    unsigned breaks[size]={};
    void onConstraintBreak(PxConstraintInfo* info,PxU32 n) override
    {
        for(unsigned i=0;i<n;i++) {
            unsigned id=0;
            while(id<size && joints[id]!=info[i].externalReference) ++id;
            if(id==size || !joints[id] || info[i].constraint!=joints[id]->getConstraint()) valid=false;
            else ++breaks[id];
        }
    }
};

static bool test(PxPhysics& physics,DeviceContext& context,FILE* trace,PxSolverType::Enum solver)
{
    Dispatcher dispatcher;
    Events events;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.gravity=PxVec3(0,-8,0);
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=notifyContacts;
    desc.simulationEventCallback=&events;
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
    auto* shape=physics.createShape(PxSphereGeometry(0.125f),*material);
    bool ok=true;
    PxRigidDynamic* bodies[size]={};
    for(unsigned i=0;i<size;i++) {
        Kind kind=Kind(i%Count);
        unsigned rep=i/Count;
        const PxVec3 base(0,0,float(i)*4);
        PxVec3 shift(0);
        PxQuat q(PxIdentity);
        if((kind>=Distance && kind<=LinearSoft) || kind==Full) shift=PxVec3(0.375f,-0.25f,0);
        if(kind==Twist || kind==TwistExtended) q=PxQuat(kind==Twist ? 0.5f : 3.5f,PxVec3(1,0,0));
        if(kind>=Cone) q=PxQuat(0.5f,rep%2 ? PxVec3(0,0,1) : PxVec3(0,1,0));
        if(kind==Full) q=PxQuat(0.5f,PxVec3(0,0.6f,0.8f));
        auto* b=bodies[i]=physics.createRigidDynamic(PxTransform(base+shift,q));
        ok &= b->attachShape(*shape);
        b->setAngularDamping(0);
        b->setMaxAngularVelocity(128);
        b->setSleepThreshold(0);
        b->setMass(rep>=3 ? 2.f : 1.f);
        ok &= scene->addActor(*b);
        const PxTransform origin(PxIdentity),world(base);
        if(kind==Fixed) events.joints[i]=PxFixedJointCreate(physics,b,origin,nullptr,world);
        else {
            auto* j=rep%2 ? PxD6JointCreate(physics,b,origin,nullptr,world) : PxD6JointCreate(physics,nullptr,world,b,origin);
            if(!j) { ok=false; break; }
            events.joints[i]=j;
            configure(*j,kind,rep,physics.getTolerancesScale());
            if(rep==2) j->setInvMassScale1(0.5f);
            if(rep==3) j->setInvInertiaScale0(0.5f);
            if(rep==4) j->setConstraintFlag(PxConstraintFlag::eDISABLE_PREPROCESSING,true);
        }
    }
    for(unsigned f=0;ok && f<12;f++) {
        for(unsigned i=0;i<size;i++) {
            if(i%Count==LinearDrive && f==6)
                static_cast<PxD6Joint*>(events.joints[i])->setDrivePosition(PxTransform(PxVec3(-0.25f,0,0)));
            if(i%Count==Locked && (f==3 || f==5))
                events.joints[i]->setConstraintFlag(PxConstraintFlag::eDISABLE_CONSTRAINT,f==3);
        }
        scene->simulate(1.f/64);
        if(!scene->fetchResults(true)) { ok=false; break; }
        for(unsigned i=0;i<size;i++) {
            auto* c=events.joints[i]->getConstraint();
            bool broken=c->getFlags().isSet(PxConstraintFlag::eBROKEN);
            const auto pose=bodies[i]->getGlobalPose();
            PxVec3 force(0),torque(0);
            c->getForce(force,torque);
            ok &= events.valid && broken==(i%Count==Break) && events.breaks[i]==unsigned(broken) &&
                  pose.isValid() && force.isFinite() && torque.isFinite();
            std::fprintf(trace,"d %u %u %u %u",f,i,unsigned(broken),events.breaks[i]);
            for(auto u : {pose.p,pose.q.getImaginaryPart(),bodies[i]->getLinearVelocity(),bodies[i]->getAngularVelocity(),force,torque})
                std::fprintf(trace," %.9g %.9g %.9g",double(u.x),double(u.y),double(u.z));
            std::fprintf(trace," %.9g\n",double(pose.q.w));
        }
    }
    for(auto* j:events.joints) if(j) j->release();
    for(auto* b:bodies) if(b) b->release();
    shape->release();
    material->release();
    scene->release();
    std::printf("Scene D6 %u configurations, %u joints: %s\n",unsigned(Count),size,ok ? "PASS" : "FAIL");
    return ok;
}
}
