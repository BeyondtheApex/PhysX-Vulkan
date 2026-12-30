// SPDX-License-Identifier: Apache-2.0
// Paired impacts in independent horizontal lanes. Actor insertion, physical
// layout and launch order are deliberately different permutations.
constexpr PxU32 period=96,retire=20,witness=16;
constexpr float speed56=3.75f;
struct Body56
{
    PxRigidDynamic* actor=nullptr;
    PxVec3 rest=PxVec3(0);
    PxU32 id=0;
};
struct Events56 final : PxSimulationEventCallback
{
    std::atomic<PxU64> found{0},lost{0};
    std::atomic<bool> unexpected{false};
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,const PxU32) override {}
    void onContact(const PxContactPairHeader& h,const PxContactPair* pairs,PxU32 count) override
    {
        if(h.flags & (PxContactPairHeaderFlag::eREMOVED_ACTOR_0|PxContactPairHeaderFlag::eREMOVED_ACTOR_1))
        {
            unexpected=true;
            return;
        }
        const auto* a=static_cast<const Body56*>(h.actors[0]->userData);
        const auto* b=static_cast<const Body56*>(h.actors[1]->userData);
        if(!a || !b || (a->id^b->id)!=1) { unexpected=true; return; }
        for(PxU32 i=0;i<count;++i)
        {
            if(pairs[i].events & PxPairFlag::eNOTIFY_TOUCH_FOUND) ++found;
            if(pairs[i].events & PxPairFlag::eNOTIFY_TOUCH_LOST) ++lost;
        }
    }
    static PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                                PxPairFlags& f,const void*,PxU32)
    {
        f=PxPairFlag::eCONTACT_DEFAULT|PxPairFlag::eNOTIFY_TOUCH_FOUND|PxPairFlag::eNOTIFY_TOUCH_LOST;
        return PxFilterFlag::eDEFAULT;
    }
};

struct World56
{
    PxScene* scene=nullptr;
    PxMaterial* material=nullptr;
    std::vector<Body56> bodies;
    std::vector<PxRigidDynamic*> spacers;
    std::vector<PxU32> pulses[period];
    PxU32 holes=0;
    ~World56()
    {
        PX_RELEASE(scene);
        for(auto& body:bodies) PX_RELEASE(body.actor);
        for(auto*& b:spacers) PX_RELEASE(b);
        PX_RELEASE(material);
    }
    static PxVec3 axis(PxU32 lane)
    {
        return (lane&1)?PxVec3(0,0,1):PxVec3(1,0,0);
    }
    bool create(PxPhysics& sdk,PxU32 count)
    {
        bodies.resize(count);
        std::vector<PxU32> order(count);
        for(PxU32 i=0;i<count;++i) order[i]=i;
        PxU32 rng=0x295b8fd1u;
        for(PxU32 i=count;i>1;--i)
        {
            rng^=rng<<13;
            rng^=rng>>17;
            rng^=rng<<5;
            std::swap(order[i-1],order[rng%i]);
        }
        const PxU32 width=PxU32(std::ceil(std::sqrt(double(count/2))));
        for(PxU32 lane=0;lane<count/2;++lane)
            pulses[(lane*37u)%period].push_back(lane);
        for(PxU32 row=0;row<count;++row)
        {
            const PxU32 id=order[row],lane=id/2;
            auto& b=bodies[id];
            const float r=.25f+.015625f*float(lane%5);
            const float halfGap=.25f+.03125f*float((lane/5)%4);
            const PxVec3 center(4.f*float(lane%width),2.f,4.f*float(lane/width));
            b.id=id;
            b.rest=center+axis(lane)*((id&1)?r+halfGap:-(r+halfGap));
            auto* actor=b.actor=sdk.createRigidDynamic(PxTransform(b.rest));
            if(!actor || !PxRigidActorExt::createExclusiveShape(*actor,PxSphereGeometry(r),*material))
                return false;
            actor->userData=&b;
            actor->setMass(1.f);
            actor->setMassSpaceInertiaTensor(PxVec3(.4f*r*r));
            actor->setLinearDamping(0);
            actor->setWakeCounter(0);
            if(!scene->addActor(*actor)) return false;
            // These temporary fixtures receive live handles in the bootstrap
            // step and are then removed. No further actors are added.
            if(row%11==4)
            {
                const PxU32 j=PxU32(spacers.size());
                const PxVec3 pos(4.f*float(j%width),6.f,4.f*float(j/width));
                auto* extra=sdk.createRigidDynamic(PxTransform(pos));
                if(!extra) return false;
                spacers.push_back(extra);
                if(!PxRigidActorExt::createExclusiveShape(*extra,PxBoxGeometry(.2f,.2f,.2f),*material) ||
                   !scene->addActor(*extra)) return false;
            }
        }
        return true;
    }
    bool step()
    {
        PxU32 status=0;
        return scene->simulate(1.f/60.f) && scene->fetchResults(true,&status) && !status;
    }
    bool bootstrap()
    {
        if(!step()) return false;
        holes=PxU32(spacers.size());
        for(auto*& b:spacers)
        {
            scene->removeActor(*b,false);
            PX_RELEASE(b);
        }
        spacers.clear();
        return holes && scene->getNbActors(PxActorTypeFlag::eRIGID_DYNAMIC)==bodies.size();
    }
    void pulse(PxU32 i)
    {
        if(i>=retire) for(PxU32 lane:pulses[(i-retire)%period])
        {
            for(PxU32 id=2*lane;id<2*lane+2;++id)
            {
                auto& b=bodies[id];
                b.actor->setGlobalPose(PxTransform(b.rest),false);
                b.actor->putToSleep();
            }
        }
        const PxU32 side=(i/period)&1u;
        for(PxU32 lane:pulses[i%period])
        {
            auto& launcher=bodies[2*lane+side];
            launcher.actor->setLinearVelocity(axis(lane)*(side?-speed56:speed56),true);
        }
    }
};

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,const bench::Options& o,Errors& errors)
{
    Events56 events;
    World56 w;
    PxSceneDesc d(sdk.getTolerancesScale());
    d.gravity=PxVec3(0);
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_PCM;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.solverType=o.tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    d.cpuDispatcher=&cpu;
    d.filterShader=PxDefaultSimulationFilterShader;
    if(o.check) { d.simulationEventCallback=&events; d.filterShader=Events56::filter; }
#ifdef TEST_CUDA
    d.cudaContextManager=&ctx;
    w.scene=sdk.createScene(d);
#else
    w.scene=PxCreateVulkanScene(sdk,d,ctx);
#endif
    w.material=sdk.createMaterial(.42f,.36f,.70f);
    if(!w.scene || !w.material || !w.create(sdk,o.count) || !w.bootstrap() || errors.failed) return false;
    bench::Timer timer(o);
    PxU32 peakAwake=0,finalSleeping=0;
    PxU64 launched=0,verified=0,retired=0;
    float minTransfer=PX_MAX_F32,maxSpeed2=0;
    double energy=0,sumTravel=0;
    for(PxU32 i=0;i<o.warmup+o.frames;++i)
    {
        w.pulse(i);
        launched+=w.pulses[i%period].size();
        timer.begin(ctx);
        if(!w.step()) return false;
        timer.end();
        if(errors.failed || events.unexpected) return false;
        // Each launched pair is inspected after impact but before reset.
        if(i>=witness) for(PxU32 lane:w.pulses[(i-witness)%period])
        {
            const PxU32 side=((i-witness)/period)&1u;
            const auto& receiver=w.bodies[2*lane+(1-side)];
            const PxVec3 normal=World56::axis(lane)*(side?-1.f:1.f);
            const float dx=(receiver.actor->getGlobalPose().p-receiver.rest).dot(normal);
            const float transfer=receiver.actor->getLinearVelocity().dot(normal);
            if(!(dx>.1f && transfer>1.5f) || receiver.actor->isSleeping())
            {
                std::printf("Missing impact frame=%u lane=%u dx=%.9g transfer=%.9g\n",i,lane,dx,transfer);
                return false;
            }
            minTransfer=PxMin(minTransfer,transfer);
            ++verified;
        }
        if(i>=retire) for(PxU32 lane:w.pulses[(i-retire)%period])
        {
            const auto& a=w.bodies[2*lane];
            const auto& b=w.bodies[2*lane+1];
            if(!a.actor->isSleeping() || !b.actor->isSleeping() ||
               (a.actor->getGlobalPose().p-a.rest).magnitudeSquared()>1.e-8f ||
               (b.actor->getGlobalPose().p-b.rest).magnitudeSquared()>1.e-8f)
            {
                std::printf("Unexpected reactivation frame=%u lane=%u\n",i,lane);
                return false;
            }
            ++retired;
        }
        if(!o.check && i+1<o.warmup+o.frames) continue;
        Signature47 sig;
        PxU32 sleeping=0;
        energy=sumTravel=0;
        for(const auto& b:w.bodies)
        {
            const PxTransform p=b.actor->getGlobalPose();
            const PxVec3 v=b.actor->getLinearVelocity(),spin=b.actor->getAngularVelocity();
            const PxU32 asleep=PxU32(b.actor->isSleeping());
            const float counter=b.actor->getWakeCounter();
            const PxVec3 offset=p.p-b.rest;
            const PxVec3 dir=World56::axis(b.id/2);
            const float travel=offset.dot(dir);
            if(!p.isFinite() || !p.q.isUnit() || !v.isFinite() || !spin.isFinite() || !std::isfinite(counter) ||
               (offset-dir*travel).magnitudeSquared()>1.e-6f || std::abs(travel)>1.5f ||
               (asleep && (v.magnitudeSquared()!=0 || spin.magnitudeSquared()!=0 || counter!=0)))
            {
                std::printf("Invalid body frame=%u id=%u asleep=%u travel=%.9g\n",i,b.id,asleep,travel);
                return false;
            }
            sleeping+=asleep;
            maxSpeed2=PxMax(maxSpeed2,v.magnitudeSquared());
            sumTravel+=std::abs(travel);
            energy+=.5*(v.magnitudeSquared()+spin.dot(b.actor->getMassSpaceInertiaTensor().multiply(spin)));
            if(o.check)
            {
                sig.add(&p.p,sizeof(PxVec3));
                sig.add(&p.q,sizeof(PxQuat));
                sig.add(&v,sizeof(PxVec3));
                sig.add(&spin,sizeof(PxVec3));
                sig.add(&asleep,sizeof(asleep));
                sig.add(&counter,sizeof(counter));
            }
        }
        if(!std::isfinite(energy) || sleeping<o.count/3 || sleeping==o.count) return false;
        peakAwake=PxMax(peakAwake,o.count-sleeping);
        finalSleeping=sleeping;
        if(o.check)
        {
            const PxU64 eventCounts[]={events.found.load(),events.lost.load()};
            sig.add(eventCounts,sizeof(eventCounts));
            sig.report(i);
        }
    }
    timer.report(ctx,o);
    const PxU64 found=events.found.load(),lost=events.lost.load();
    std::printf("STATE bodies=%u removed=%u launches=%llu witnessed=%llu retired=%llu sleeping=%u "
                "peakSampledAwake=%u impactSpeedMin=%.9g maxSampledSpeed=%.9g travel=%.12g energy=%.12g "
                "found=%llu lost=%llu\n",o.count,w.holes,(unsigned long long)launched,(unsigned long long)verified,
                (unsigned long long)retired,finalSleeping,peakAwake,minTransfer,std::sqrt(maxSpeed2),sumTravel,
                energy,(unsigned long long)found,(unsigned long long)lost);
    return verified && (!o.check || (found>=verified && lost>=retired));
}
