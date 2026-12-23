// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace thresholds {
constexpr PxU32 found=PxPairFlag::eNOTIFY_THRESHOLD_FORCE_FOUND;
constexpr PxU32 persist=PxPairFlag::eNOTIFY_THRESHOLD_FORCE_PERSISTS;
constexpr PxU32 lost=PxPairFlag::eNOTIFY_THRESHOLD_FORCE_LOST;
constexpr PxU32 mask=found|persist|lost;

static PxFilterFlags report(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                            PxPairFlags& flags,const void*,PxU32)
{
    if(a.word0 || b.word0) {
        flags=PxPairFlag::eCONTACT_DEFAULT;
        return PxFilterFlag::eDEFAULT;
    }
    flags=PxPairFlag::eCONTACT_DEFAULT|PxPairFlag::eNOTIFY_THRESHOLD_FORCE_FOUND|
          PxPairFlag::eNOTIFY_THRESHOLD_FORCE_PERSISTS|PxPairFlag::eNOTIFY_THRESHOLD_FORCE_LOST|
          PxPairFlag::eNOTIFY_CONTACT_POINTS|PxPairFlag::eNOTIFY_TOUCH_FOUND|
          PxPairFlag::eNOTIFY_TOUCH_PERSISTS|PxPairFlag::eNOTIFY_TOUCH_LOST;
    return PxFilterFlag::eDEFAULT;
}

struct Sample
{
    unsigned events,patches,count;
    float impulse;
};
struct Log final : ContactLog
{
    std::vector<Sample> records;
    void onContact(const PxContactPairHeader& h,const PxContactPair* pairs,PxU32 count) override
    {
        const uintptr_t tag=reinterpret_cast<uintptr_t>(h.actors[0]->userData ? h.actors[0]->userData : h.actors[1]->userData);
        for(unsigned i=0;i<count;i++) {
            const auto& p=pairs[i];
            const uintptr_t shape=reinterpret_cast<uintptr_t>(p.shapes[0]->userData ? p.shapes[0]->userData : p.shapes[1]->userData);
            if(!tag || tag+shape>records.size()) { valid=false; return; }
            Sample& r=records[tag-1+shape];
            if(r.events) { valid=false; return; }
            r.events=PxU32(p.events);
            r.patches=p.patchCount;
            PxContactPairPoint pts[24];
            r.count=p.extractContacts(pts,24);
            valid &= r.count==p.contactCount;
            for(unsigned j=0;j<r.count;j++) {
                valid &= pts[j].impulse.isFinite();
                r.impulse+=pts[j].impulse.magnitude();
            }
        }
    }
};
enum Kind { Single, Dynamic, Kinematic, Many, Compound, Corner };

static bool test(PxPhysics& physics,DeviceContext& context,FILE* trace,Kind kind,PxSolverType::Enum solver)
{
    Dispatcher dispatcher;
    Log log;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=report;
    desc.simulationEventCallback=&log;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=solver;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene) return false;
    auto* material=physics.createMaterial(0.f,0.f,0.f);
    const unsigned n=kind==Many ? 257 : 1;
    const unsigned shapes=kind==Compound ? 2 : 1;
    log.records.resize(n*shapes);
    // In SDK 5.9.1 CUDA TGS initializes the change mask using only dynamic
    // contact batches. Use disjoint dynamic pairs in the shared fixture.
    // The Vulkan-only run also exercises the unpadded static-only case.
    std::vector<PxRigidDynamic*> extra;
    if(trace && kind!=Dynamic) {
        for(unsigned i=0;i<2*n;i++) {
            auto* b=physics.createRigidDynamic(PxTransform(PxVec3(float(2*(i/2)),10.f+float(i%2),0)));
            auto* shape=physics.createShape(PxSphereGeometry(0.5f),*material);
            shape->setSimulationFilterData(PxFilterData(1,0,0,0));
            if(!b->attachShape(*shape) || !scene->addActor(*b)) return false;
            shape->release();
            extra.push_back(b);
        }
    }
    const PxTransform pose(PxVec3(0,-0.5f,0));
    auto* other=(kind==Dynamic || kind==Kinematic) ? physics.createRigidDynamic(pose) : nullptr;
    PxRigidActor* base=other ? static_cast<PxRigidActor*>(other) : physics.createRigidStatic(pose);
    if(kind==Kinematic) other->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
    auto* ground=kind==Corner ? triangleSurface(physics,*material,2) :
        kind==Dynamic ? physics.createShape(PxSphereGeometry(0.5f),*material) :
                        physics.createShape(PxBoxGeometry(512,0.5f,2),*material);
    bool ok=base->attachShape(*ground) && scene->addActor(*base);
    ground->release();
    std::vector<PxRigidDynamic*> bodies(n);
    for(unsigned i=0;i<n;i++) {
        auto* body=physics.createRigidDynamic(PxTransform(PxVec3(float(2*i)-float(n-1),0.5f,0)));
        bodies[i]=body;
        body->userData=reinterpret_cast<void*>(uintptr_t(i*shapes+1));
        if(shapes==2) body->setRigidDynamicLockFlag(PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z,true);
        for(unsigned j=0;j<shapes;j++) {
            auto* shape=physics.createShape(PxSphereGeometry(0.5f),*material);
            shape->userData=reinterpret_cast<void*>(uintptr_t(j));
            if(shapes==2) shape->setLocalPose(PxTransform(PxVec3(j ? 1.f : -1.f,0,0)));
            ok &= body->attachShape(*shape);
            shape->release();
        }
        ok &= scene->addActor(*body);
    }

    // Exact binary step. Begin with force below the limit, then cross,
    // sustain, hit equality, cross again and remove all normal impulse.
    constexpr float dt=1.f/64;
    const float limits[]={12,6,6,8,4,4,4,4,12,6};
    std::vector<bool> previous(n*shapes,false);
    unsigned begins=0,continues=0,ends=0;
    for(unsigned f=0;f<10 && ok;f++) {
        for(unsigned i=0;i<extra.size();i++)
            extra[i]->setLinearVelocity(PxVec3(0,i%2 ? -0.125f : 0.125f,0));
        const float speed=(f==5 ? 0.f : 8.f)*dt;
        if(other) {
            other->setContactReportThreshold(f%2 ? limits[f] : 100.f);
            if(kind==Dynamic) other->setLinearVelocity(PxVec3(0,speed,0));
            else other->setKinematicTarget(pose);
        }
        for(unsigned i=0;i<n;i++) {
            auto& b=*bodies[i];
            const float limit=kind==Many ? limits[(f+i)%10] : other && f%2 ? 100.f : limits[f];
            b.setContactReportThreshold(limit);
            b.setLinearVelocity(PxVec3(kind==Corner ? -speed*0.5f : 0.f,-speed,0));
        }
        std::fill(log.records.begin(),log.records.end(),Sample{});
        PxU32 error=0;
        ok &= scene->simulate(dt) && scene->fetchResults(true,&error) && !error && log.valid;
        for(unsigned i=0;i<n*shapes;i++) {
            auto& r=log.records[i];
            const unsigned flags=r.events&mask;
            begins+=flags==found;
            continues+=flags==persist;
            ends+=flags==lost;
            const float force=f==5 ? 0.f : kind==Corner ? 12.f : 8.f;
            const bool above=force>limits[kind==Many ? (f+i)%10 : f];
            const unsigned expected=(f ? PxPairFlag::eNOTIFY_TOUCH_PERSISTS : PxPairFlag::eNOTIFY_TOUCH_FOUND) |
                (above ? (previous[i] ? persist : found) : (previous[i] ? lost : 0u));
            previous[i]=above;
            const unsigned points=kind==Corner ? 2 : 1;
            bool valid=r.patches==points && r.count==points && PxAbs(r.impulse-force*dt/float(shapes))<=2e-6f;
#ifdef TEST_CUDA
            // Duplicate node keys can produce mutually exclusive bits in the
            // SDK. Preserve the raw samples for exact checks in CompareTraces.
            if(kind!=Compound && kind!=Corner)
#endif
                valid &= r.events==expected;
            if(!valid) {
                std::fprintf(stderr,"Threshold %u/%u/%u events %x expected %x patches %u points %u impulse %.9g\n",
                             kind,f,i,r.events,expected,r.patches,r.count,r.impulse);
                ok=false;
            }
            if(trace) std::fprintf(trace,"%c %u %u %u %u %u %u %.9g\n",solver==PxSolverType::ePGS ? 'T' : 't',
                                  kind,f,i,r.events,r.patches,r.count,r.impulse);
        }
    }
    if(ok && kind==Single) {
        auto& b=*bodies[0];
        unsigned step=0;
        auto check=[&](unsigned expected) {
            ++step;
            for(unsigned i=0;i<extra.size();i++)
                extra[i]->setLinearVelocity(PxVec3(0,i%2 ? -0.125f : 0.125f,0));
            log.records[0]={};
            PxU32 error=0;
            if(!scene->simulate(dt) || !scene->fetchResults(true,&error) || error || !log.valid) return false;
            if(log.records[0].events==expected) return true;
            std::fprintf(stderr,"Threshold lifetime %u: expected %x, got %x\n",step,expected,log.records[0].events);
            return false;
        };
        b.putToSleep();
        ok=check(lost);
        ok &= check(0) && b.isSleeping();
        b.wakeUp();
        b.setContactReportThreshold(16.f);
        ok &= check(PxPairFlag::eNOTIFY_TOUCH_PERSISTS);
        b.setContactReportThreshold(0.f);
        b.setLinearVelocity(PxVec3(0,-8.f*dt,0));
        ok &= check(PxPairFlag::eNOTIFY_TOUCH_PERSISTS|found);
        for(unsigned i=0;i<8 && ok;i++) {
            b.setGlobalPose(PxTransform(PxVec3(0,5,0)));
            ok &= check(PxPairFlag::eNOTIFY_TOUCH_LOST|lost);
            ok &= check(0);
            b.setGlobalPose(PxTransform(PxVec3(0,0.5f,0)));
            b.setLinearVelocity(PxVec3(0,-8.f*dt,0));
            ok &= check(PxPairFlag::eNOTIFY_TOUCH_FOUND|found);
        }
    }
    std::printf("Threshold %u (%s): %u found, %u persistent, %u lost, valid %u\n",kind,trace ? "shared" : "isolated",begins,continues,ends,unsigned(ok));
    if(trace) std::fflush(trace);
    for(auto* b:extra) b->release();
    std::fflush(stdout);
    for(auto* b:bodies) b->release();
    base->release();
    material->release();
    scene->release();
    return ok;
}
}
