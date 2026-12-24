// SPDX-License-Identifier: Apache-2.0
// Included by ParticleBoxReference.cpp for both SDKs.
struct LinkTrace
{
    Trace propagated;
#ifndef TEST_CUDA
    FILE* stock=nullptr;
    float stockPeak=0;
    unsigned differences=0,frames=0;
#endif
    bool check(const float (&row)[46],unsigned frame)
    {
#ifndef TEST_CUDA
        const unsigned prior=differences;
        float original[46];
        if(std::fread(original,sizeof(original),1,stock)!=1) return false;
        for(unsigned k=0;k<46;++k)
        {
            const float error=PxAbs(original[k]-row[k]);
            if(!PxIsFinite(error)) return false;
            stockPeak=PxMax(stockPeak,error);
            differences+=unsigned(error>1.e-5f);
        }
        if(prior!=differences) ++frames;
#endif
        return propagated.sample(row,frame);
    }
};

static bool runLink(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,bool tgs,
                    LinkTrace& trace,unsigned motion,bool fixed,bool rootHit,bool mixed,bool impact)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    if(tgs) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    desc.gravity=PxVec3(0);
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
    auto* system=sdk.createPBDParticleSystem(ctx);
    auto* user=sdk.createParticleBuffer(count+1,&ctx);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
    auto* system=PxCreateVulkanPBDParticleSystem(sdk,ctx);
    auto* user=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
#endif
    auto* material=sdk.createPBDMaterial(.2f,0,0,.1f,0,0,0,0,0);
    auto* rigid=sdk.createMaterial(.5f,.5f,0);
    auto* tree=sdk.createArticulationReducedCoordinate();
    if(!tree || !rigid || !scene || !material || !system || !user) return false;
    PxRigidDynamic* extra=nullptr;
    if(mixed || impact)
    {
        extra=sdk.createRigidDynamic(PxTransform(impact?PxVec3(1,-.495f,0):PxVec3(10,0,0)));
        auto* other=sdk.createShape(PxSphereGeometry(.25f),*rigid,true);
        if(!extra || !other || !extra->attachShape(*other) || !scene->addActor(*extra)) return false;
        extra->setWakeCounter(5.f);
        other->release();
    }
    tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,fixed);
    tree->setSolverIterationCounts(4,1);
    auto* root=tree->createLink(nullptr,PxTransform(PxIdentity));
    auto* tip=tree->createLink(root,PxTransform(PxVec3(1,0,0)));
    if(!root || !tip) return false;
    for(auto* link:{root,tip})
    {
        link->setMass(1.f);
        link->setMassSpaceInertiaTensor(PxVec3(1.f));
        link->setLinearDamping(0.f);
        link->setAngularDamping(0.f);
        auto* shape=sdk.createShape(PxBoxGeometry(.25f,.25f,.25f),*rigid,true);
        if(!shape || !link->attachShape(*shape)) return false;
        shape->release();
    }
    auto* joint=tip->getInboundJoint();
    joint->setParentPose(PxTransform(PxVec3(.5f,0,0)));
    joint->setChildPose(PxTransform(PxVec3(-.5f,0,0)));
    using Type=PxArticulationJointType;
    joint->setJointType(!motion?Type::eFIX:motion==1?Type::ePRISMATIC:motion==2?Type::eREVOLUTE:Type::eSPHERICAL);
    if(motion) joint->setMotion(motion==1?PxArticulationAxis::eY:PxArticulationAxis::eSWING2,PxArticulationMotion::eFREE);
    if(motion==3)
    {
        joint->setMotion(PxArticulationAxis::eSWING1,PxArticulationMotion::eFREE);
        joint->setMotion(PxArticulationAxis::eTWIST,PxArticulationMotion::eFREE);
    }
    if(!scene->addArticulation(*tree) || !scene->addActor(*system)) return false;
    auto* cache=tree->createCache();
    if(!cache) return false;
    system->setSolverIterationCounts(4,1);
    system->setContactOffset(.125f);
    system->setRestOffset(.0625f);
    system->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,true);
    system->setParticleFlag(PxParticleFlag::eENABLE_SPECULATIVE_CCD,true);
    const PxU32 phase=system->createPhase(material,{});
    Particles data={};
    data.position[0]=PxVec4(PxVec3(rootHit?.0625f:1.0625f,.28125f,.03125f),1);
    data.velocity[0]=PxVec4(0.f);
    data.phase[0]=phase;
    if(!transfer(ctx,*user,data,true)) return false;
    user->setNbActiveParticles(count);
    user->raiseFlags(PxParticleBufferFlag::eALL);
    system->addParticleBuffer(user);
    for(PxU32 f=0;f<8;++f)
    {
        PxU32 error=0;
        if(!scene->simulate(.0625f) || !scene->fetchResults(true,&error) || error) return false;
        scene->fetchResultsParticleSystem();
        if(!transfer(ctx,*user,data,false)) return false;
        if(!data.position[0].isFinite() || !data.velocity[0].isFinite()) return false;
        float row[46];
        PxMemCopy(row,data.position,16);
        PxMemCopy(row+4,data.velocity,16);
        unsigned at=8;
        for(auto* link:{root,tip})
        {
            const auto pose=link->getGlobalPose();
            const auto v=link->getLinearVelocity();
            const auto w=link->getAngularVelocity();
            if(!pose.isValid()) return false;
            PxMemCopy(row+at,&pose,28);
            PxMemCopy(row+at+7,&v,12);
            PxMemCopy(row+at+10,&w,12);
            at+=13;
        }
        tree->copyInternalStateToCache(*cache,PxArticulationCacheFlag::eLINK_INCOMING_JOINT_FORCE);
        for(unsigned i=0;i<2;++i)
        {
            const auto& wrench=cache->linkIncomingJointForce[i];
            PxMemCopy(row+at,&wrench.force,12);
            PxMemCopy(row+at+3,&wrench.torque,12);
            at+=6;
        }
        if(!trace.check(row,f)) return false;
    }
    cache->release();
    system->release(); user->release(); material->release(); tree->release();
    if(extra) extra->release();
    rigid->release(); scene->release();
    return true;
}

static bool linkSuite(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,const char* path,const char* stock,bool mixed)
{
    LinkTrace trace={};
#ifdef TEST_CUDA
    PX_UNUSED(stock);
    if(fopen_s(&trace.propagated.file,path,"wb")) return false;
#else
    if(fopen_s(&trace.propagated.file,path,"rb")) return false;
    if(fopen_s(&trace.stock,stock,"rb")) { std::fclose(trace.propagated.file); return false; }
#endif
    bool ok=true;
    // In replay, also check the first 32 scenes with a non-contacting
    // dynamic body. This selects a distinct solver path with identical inputs.
    const unsigned cases=mixed?32:64;
    for(unsigned i=0;i<cases && ok;++i)
    {
        ok=runLink(sdk,ctx,cpu,(i&1)!=0,trace,(i/8)%4,(i&2)!=0,(i&4)!=0,mixed,i>=32);
#ifndef TEST_CUDA
        // Stock child propagation depends on the other active partitions.
        // Keep both the expected divergence set and a full numerical check
        // against the isolated propagation diagnostic for every frame.
        const bool affected=!(i&4) && i!=2 && i!=3;
        if(affected!=(trace.stockPeak>1.e-5f)) ok=false;
        trace.stockPeak=0;
#endif
        if(!ok) std::printf("Particle link case %u bystander %u failed\n",i,unsigned(mixed));
    }
#ifndef TEST_CUDA
    if(!mixed)
        for(auto* file:{trace.stock,trace.propagated.file})
            if(std::fgetc(file)!=EOF || std::ferror(file)) ok=false;
    if(std::fclose(trace.stock)) ok=false;
    if(ok) std::printf("Particle links %s: %u propagation diagnostic frames matched, max %.9g, stock CUDA differs in %u frames (%u components)\n",
                      mixed?"bystander":"standalone and impact",8*cases,trace.propagated.peak,trace.frames,trace.differences);
#endif
    if(std::fclose(trace.propagated.file)) ok=false;
    return ok;
}
