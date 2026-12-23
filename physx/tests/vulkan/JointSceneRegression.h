// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace jointscene {
enum Mode { WorldB, WorldA, Dynamic, Moving, Break, Loaded, Custom, Churn, MovingRow,
            D6Dynamic, D6Moving, D6Loaded, D6Churn };

struct Events final : ContactLog
{
    PxConstraint* expected=nullptr;
    PxJoint* owner=nullptr;
    unsigned breaks=0;
    void onConstraintBreak(PxConstraintInfo* info,PxU32 n) override
    {
        for(unsigned i=0;i<n;i++) {
            valid &= info[i].constraint==expected && info[i].externalReference==owner;
            ++breaks;
        }
    }
};

struct CustomRow final : PxConstraintConnector
{
    struct Data { CustomRow* self; float target; } data={this,0.5f};
    std::atomic<unsigned> calls{0};
    bool released=false;
    float seen=0;
    static PxU32 prepare(Px1DConstraint* rows,PxVec3p& offset,PxU32 capacity,PxConstraintInvMassScale& scales,
                         const void* block,const PxTransform& a,const PxTransform& b,bool extended,PxVec3p& ra,PxVec3p& rb)
    {
        const auto& params=*static_cast<const Data*>(block);
        if(!extended || capacity!=20 || rows[0].minImpulse!=-PX_MAX_F32 || rows[0].maxImpulse!=PX_MAX_F32 ||
           rows[0].flags || !rows[0].linear0.isZero() || scales.linear0!=1 || scales.angular1!=1) return 0;
        ++params.self->calls;
        params.self->seen=b.p.x;
        offset=PxVec3p(0.f);
        ra=PxVec3p(a.p);
        rb=PxVec3p(b.p);
        scales.linear0=0.5f;
        auto& row=rows[0];
        row.linear0=row.linear1=PxVec3(1,0,0);
        row.flags=Px1DConstraintFlag::eOUTPUT_FORCE;
        row.velocityTarget=params.target;
        row.minImpulse=-0.25f;
        row.maxImpulse=0.25f;
        return 1;
    }
    void* prepareData() override { return &data; }
    bool updatePvdProperties(pvdsdk::PvdDataStream&,const PxConstraint*,PxPvdUpdateType::Enum) const override { return false; }
    void updateOmniPvdProperties() const override {}
    void onConstraintRelease() override { released=true; }
    void onComShift(PxU32) override {}
    void onOriginShift(const PxVec3&) override {}
    void* getExternalReference(PxU32& type) override { type=PX_MAX_U32; return this; }
    PxBase* getSerializable() override { return nullptr; }
    PxConstraintSolverPrep getPrep() const override { return prepare; }
    const void* getConstantBlock() const override { return &data; }
};

static bool test(PxPhysics& physics,DeviceContext& context,FILE* trace,Mode mode,PxSolverType::Enum solver)
{
    Dispatcher dispatcher;
    Events events;
    CustomRow custom;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.gravity=PxVec3(0,-8,0);
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=notifyContacts;
    desc.simulationEventCallback=&events;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=solver;
    const bool dynamicPair=mode==Dynamic || mode==D6Dynamic;
    const bool churn=mode==Churn || mode==D6Churn;
    const bool movingPair=mode==Moving || mode==MovingRow || mode==D6Moving;
    const bool loaded=mode==Loaded || mode==D6Loaded;
    if(solver==PxSolverType::eTGS && (dynamicPair || churn))
        desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene) return false;
    auto* material=physics.createMaterial(0,0,0);
    bool ok=scene->getSolverType()==solver;
    auto add=[&](float x,float y,bool moving=false) {
        auto* actor=physics.createRigidDynamic(PxTransform(PxVec3(x,y,0)));
        auto* shape=physics.createShape(PxSphereGeometry(0.5f),*material);
        ok &= actor->attachShape(*shape);
        shape->release();
        actor->setAngularDamping(0);
        actor->setSleepThreshold(0);
        if(moving) actor->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        ok &= scene->addActor(*actor);
        return actor;
    };
    auto* a=add(0,0.5f);
    auto* b=dynamicPair || movingPair || loaded ? add(0,2.5f,movingPair) : nullptr;
    PxRigidStatic* ground=nullptr;
    if(loaded) {
        ground=physics.createRigidStatic(PxTransform(PxVec3(0,-0.5f,0)));
        auto* slab=physics.createShape(PxBoxGeometry(5,0.5f,5),*material);
        ok &= ground->attachShape(*slab) && scene->addActor(*ground);
        slab->release();
    }
    const PxTransform origin(PxIdentity),world(PxVec3(0,0.5f,0));
    PxJoint* joint=nullptr;
    PxConstraint* c=nullptr;
    auto make=[&](bool reverse) {
        if(mode==Custom || mode==MovingRow) {
            const PxConstraintShaderTable table={CustomRow::prepare,nullptr,PxConstraintFlag::eENABLE_EXTENDED_LIMITS};
            c=physics.createConstraint(a,b,custom,table,sizeof(custom.data));
        } else {
            if(mode>=D6Dynamic && !reverse) {
                if(b) joint=PxD6JointCreate(physics,a,PxTransform(PxVec3(0,1,0)),b,PxTransform(PxVec3(0,-1,0)));
                else joint=PxD6JointCreate(physics,a,origin,nullptr,world);
            }
            else if(b) joint=PxFixedJointCreate(physics,a,PxTransform(PxVec3(0,1,0)),b,PxTransform(PxVec3(0,-1,0)));
            else if(reverse) joint=PxFixedJointCreate(physics,nullptr,world,a,origin);
            else joint=PxFixedJointCreate(physics,a,origin,nullptr,world);
            c=joint ? joint->getConstraint() : nullptr;
        }
        ok &= c!=nullptr;
    };
    if(mode==MovingRow) custom.data.target=0;
    make(mode==WorldA);
    if(mode==Break && c) {
        events.expected=c; events.owner=joint;
        joint->setBreakForce(1.f,PX_MAX_F32);
    }
    if(dynamicPair || mode==WorldA) a->setLinearVelocity(PxVec3(0.5f,0,0));
    if(mode==WorldB) a->setAngularVelocity(PxVec3(0,0,0.5f));
    float peak=0;
    for(unsigned f=0;ok && f<12;f++)
    {
        const float dt=f%3==1 ? 1.f/128 : 1.f/64;
        if(movingPair) b->setKinematicTarget(PxTransform(PxVec3(float(f+1)/128,2.5f,0)));
        if(mode==Custom) {
            if(f==3 || f==6) c->setFlag(PxConstraintFlag::eDISABLE_CONSTRAINT,f==3);
            if(f==7) { custom.data.target=-0.5f; c->markDirty(); }
        }
        if(churn) {
            if(f==2) a->putToSleep();
            if(f==4) a->wakeUp();
            if(f==6 || f==9) {
                joint->release(); joint=nullptr;
                make(f==6);
                if(!ok) break;
            }
        }
        scene->simulate(dt);
        if(!scene->fetchResults(true)) { ok=false; break; }
        PxVec3 force(0),torque(0);
        c->getForce(force,torque);
        if(mode==MovingRow) ok &= custom.seen==float(f)/128;
        const auto pose=a->getGlobalPose();
        const auto v=a->getLinearVelocity(),w=a->getAngularVelocity();
        const bool broken=c->getFlags().isSet(PxConstraintFlag::eBROKEN);
        peak=PxMax(peak,force.magnitude());
        ok &= events.valid && broken==(mode==Break) && events.breaks==unsigned(mode==Break) &&
              pose.isValid() && force.isFinite() && torque.isFinite();
        std::fprintf(trace,"j %u %u %u %u %u %u %u",unsigned(mode),f,unsigned(broken),events.breaks,
                     unsigned(a->isSleeping()),custom.calls.load(),events.found);
        auto vector=[&](PxVec3 u) { std::fprintf(trace," %.9g %.9g %.9g",double(u.x),double(u.y),double(u.z)); };
        vector(pose.p); vector(pose.q.getImaginaryPart());
        std::fprintf(trace," %.9g",double(pose.q.w));
        vector(v); vector(w); vector(force); vector(torque);
        vector(b ? b->getGlobalPose().p : PxVec3(0));
        vector(b ? b->getLinearVelocity() : PxVec3(0));
        std::fprintf(trace,"\n");
    }
    if(mode==Custom || mode==MovingRow) {
        if(c) c->release();
        ok &= custom.released && (mode==MovingRow ? custom.calls==12 : custom.calls==9 && a->getLinearVelocity().x<0);
    }
    if(joint) joint->release();
    if(loaded) ok &= events.found!=0;
    if(mode==WorldB || mode==WorldA || movingPair || loaded || mode==Custom) ok &= peak>0;
    std::printf("Scene joints %u peak %.9g breaks %u prep %u: %s\n",unsigned(mode),double(peak),
                events.breaks,custom.calls.load(),ok ? "PASS" : "FAIL");
    a->release();
    if(b) b->release();
    if(ground) ground->release();
    material->release();
    scene->release();
    return ok;
}

struct BatchEvents final : ContactLog
{
    static constexpr unsigned limit=943;
    PxFixedJoint* joints[limit]={};
    unsigned breaks[limit]={};
    void onConstraintBreak(PxConstraintInfo* info,PxU32 n) override
    {
        for(unsigned i=0;i<n;++i) {
            unsigned id=0;
            while(id<limit && joints[id]!=info[i].externalReference) ++id;
            if(id==limit || !joints[id] || joints[id]->getConstraint()!=info[i].constraint) valid=false;
            else ++breaks[id];
        }
    }
};

// Add a kinematic endpoint and the static sentinel to reach either side
// of the 944-slot whole-island threshold, with a single dynamic slab.
static bool batch(PxPhysics& physics,DeviceContext& context,FILE* trace,unsigned count,PxSolverType::Enum solver)
{
    Dispatcher dispatcher;
    BatchEvents events;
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
    auto* shape=physics.createShape(PxSphereGeometry(0.25f),*material);
    bool ok=true;
    PxRigidDynamic* bodies[BatchEvents::limit+1]={};
    for(unsigned i=0;i<=count;++i) {
        auto* body=physics.createRigidDynamic(PxTransform(i==count ? PxVec3(0,2,0) : PxVec3(float(i)*2,0,0)));
        bodies[i]=body;
        ok &= body->attachShape(*shape);
        body->setSleepThreshold(0);
        if(i==count) body->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        else body->setMass(1.f+float(i%4)*0.25f);
        ok &= scene->addActor(*body);
    }
    const PxTransform origin(PxIdentity);
    auto make=[&](unsigned i) {
        auto* a=bodies[i];
        auto& j=events.joints[i];
        if(i==0) j=PxFixedJointCreate(physics,a,PxTransform(PxVec3(0,1,0)),bodies[count],PxTransform(PxVec3(0,-1,0)));
        else if(i%2) j=PxFixedJointCreate(physics,nullptr,a->getGlobalPose(),a,origin);
        else j=PxFixedJointCreate(physics,a,origin,nullptr,a->getGlobalPose());
        ok &= j!=nullptr;
    };
    for(unsigned i=count;i--;) make(i);
    float first=0;
    for(unsigned f=0;ok && f<12;++f) {
        bodies[count]->setKinematicTarget(PxTransform(PxVec3(float(f+1)/128,2,0)));
        for(unsigned i=1;i<count;++i) {
            auto& j=events.joints[i];
            if(f==2 && i%5==1) { j->release(); j=nullptr; }
            if(f==4 && !j) make(i);
            if(f==7 && i%13==3) j->setBreakForce(1,PX_MAX_F32);
            if(f==9 && i%13==3) { j->release(); make(i); }
        }
        if(!ok) break;
        scene->simulate(f%3==1 ? 1.f/128 : 1.f/64);
        if(!scene->fetchResults(true)) { ok=false; break; }
        if(!f) first=bodies[0]->getGlobalPose().p.x;
        for(unsigned i=0;i<count;++i) {
            auto* j=events.joints[i];
            const bool broken=j && j->getConstraint()->getFlags().isSet(PxConstraintFlag::eBROKEN);
            PxVec3 force(0),torque(0);
            if(j) j->getConstraint()->getForce(force,torque);
            const auto pose=bodies[i]->getGlobalPose();
            const auto v=bodies[i]->getLinearVelocity();
            const bool triggered=i%13==3 && f>=7;
            ok &= events.valid && events.breaks[i]==unsigned(triggered) && broken==(triggered && f<9) &&
                  pose.isValid() && v.isFinite() && force.isFinite() && torque.isFinite();
            if(f==0 && i) ok &= PxAbs(force.y-(i%2 ? -8.f : 8.f)*bodies[i]->getMass())<2e-5f;
            std::fprintf(trace,"k %u %u %u %u %u %u",count,f,i,unsigned(j!=nullptr),unsigned(broken),events.breaks[i]);
            for(auto u : {pose.p,v,force,torque})
                std::fprintf(trace," %.9g %.9g %.9g",double(u.x),double(u.y),double(u.z));
            std::fprintf(trace,"\n");
        }
    }
    for(auto* j:events.joints) if(j) j->release();
    for(auto* b:bodies) if(b) b->release();
    shape->release();
    material->release();
    scene->release();
    std::printf("Scene joint batch %u, x %.9g: %s\n",count,double(first),ok ? "PASS" : "FAIL");
    return ok;
}
}
