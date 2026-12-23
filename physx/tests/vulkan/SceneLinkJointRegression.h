// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace sceneart {
// Bit 0 reverses endpoints and bit 1 selects D6. The first four groups
// connect a free root to world, another tree, a dynamic or a kinematic.
// Repeat with force and acceleration drives, then exercise sibling,
// break, custom callback and shared contact / ordinary joint routes.
static bool extJoint(PxPhysics& physics,DeviceContext& context,bool tgs,unsigned mode,FILE* trace)
{
    Dispatcher dispatcher;
    jointscene::Events events;
    const bool breaks=mode>=36 && mode<40;
    const bool callback=mode>=40 && mode<44;
    const bool loaded=mode>=44;
    const bool same=mode>=32 && mode<36;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.gravity=PxVec3(0,-9.81f,0);
    desc.filterShader=notifyContacts;
    desc.simulationEventCallback=&events;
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
    auto* material=physics.createMaterial(0,0,0);
    if(!material) return false;
    auto* shape=physics.createShape(PxSphereGeometry(.25f),*material);
    auto* tree=physics.createArticulationReducedCoordinate();
    if(!shape || !tree) return false;
    PxArticulationLink* root=nullptr;
    PxArticulationLink* sibling=nullptr;
    if(same)
    {
        tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,true);
        root=tree->createLink(nullptr,PxTransform(PxIdentity));
        if(!root) return false;
        sibling=tree->createLink(root,PxTransform(PxVec3(0,2,0)));
    }
    auto* link=tree->createLink(root,PxTransform(PxIdentity));
    if(root)
    {
        if(!sibling || !link) return false;
        for(auto* kid:{link,sibling})
        {
            auto* pin=kid->getInboundJoint();
            pin->setParentPose(kid->getGlobalPose());
            pin->setChildPose(PxTransform(PxIdentity));
            pin->setJointType(PxArticulationJointType::ePRISMATIC);
            pin->setMotion(PxArticulationAxis::eX,PxArticulationMotion::eFREE);
            pin->setJointVelocity(PxArticulationAxis::eX,kid==link?.5f:0.f);
        }
        if(!sibling->attachShape(*shape)) return false;
    }
    if(!link || !link->attachShape(*shape) || !scene->addArticulation(*tree)) return false;
    if(!root) tree->setRootLinearVelocity(PxVec3(.5f,0,0));
    if(!root) tree->setRootAngularVelocity(PxVec3(0,.125f,.25f));
    PxRigidBody* other=nullptr;
    PxArticulationReducedCoordinate* second=nullptr;
    PxTransform arm(PxVec3(0,1,0)),end=arm;
    const PxTransform pose(PxVec3(0,2,0));
    const unsigned kind=breaks?0:callback?(mode&2?1:2):loaded?2:(mode/4)%4;
    if(root) { other=sibling; end=PxTransform(PxVec3(0,-1,0)); }
    else if(kind)
    {
        end=PxTransform(PxVec3(0,-1,0));
        if(kind==1)
        {
            second=physics.createArticulationReducedCoordinate();
            if(!second) return false;
            other=second->createLink(nullptr,pose);
            if(!other || !other->attachShape(*shape) || !scene->addArticulation(*second)) return false;
        }
        else
        {
            auto* b=physics.createRigidDynamic(pose);
            if(!b) return false;
            if(kind==3) b->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
            if(!b->attachShape(*shape) || !scene->addActor(*b)) return false;
            other=b;
        }
    }
    PxRigidStatic* support=nullptr;
    PxD6Joint* extra=nullptr;
    if(loaded)
    {
        support=physics.createRigidStatic(PxTransform(PxVec3(0,-.5f,0)));
        if(!support || !support->attachShape(*shape) || !scene->addActor(*support)) return false;
        extra=PxD6JointCreate(physics,other,PxTransform(PxIdentity),nullptr,pose);
        if(!extra) return false;
        extra->setMotion(PxD6Axis::eY,PxD6Motion::eFREE);
    }
    shape->release();
    PxRigidActor* a=link;
    PxRigidActor* b=other;
    if(mode&1) { std::swap(a,b); std::swap(arm,end); }
    PxJoint* j=nullptr;
    jointscene::CustomRow custom;
    PxConstraint* c=nullptr;
    if(callback)
    {
        const PxConstraintShaderTable table={jointscene::CustomRow::prepare,nullptr,PxConstraintFlag::eENABLE_EXTENDED_LIMITS};
        c=physics.createConstraint(a,b,custom,table,sizeof(custom.data));
    }
    else if(mode&2) j=PxD6JointCreate(physics,a,arm,b,end);
    else j=PxFixedJointCreate(physics,a,arm,b,end);
    if(j) c=j->getConstraint();
    if(!c) return false;
    if(breaks)
    {
        events.expected=c;
        events.owner=j;
        j->setBreakForce(1,PX_MAX_F32);
    }
    if(mode>=16 && mode<36 && (mode&2))
    {
        auto* dj=static_cast<PxD6Joint*>(j);
        dj->setMotion(PxD6Axis::eX,PxD6Motion::eFREE);
        dj->setDrive(PxD6Drive::eX,PxD6JointDrive(12,1,6,(mode&1)!=0));
        dj->setDrivePosition(PxTransform(PxVec3(.125f,0,0)));
        dj->setDriveVelocity(PxVec3(.05f,0,0),PxVec3(0));
    }
#ifndef TEST_CUDA
    const bool direct=(mode==2 || mode==38 || mode==46);
    sceneread::Client client;
    if(direct && !client.init(context)) return false;
#endif
    bool ok=true;
    for(unsigned i=0;i<12;i++)
    {
        if(kind==3) static_cast<PxRigidDynamic*>(other)->setKinematicTarget(PxTransform(PxVec3(.001f*(i+1),2,0)));
        if(callback)
        {
            c->setFlag(PxConstraintFlag::eDISABLE_CONSTRAINT,i==3);
            if(i==5) { custom.data.target=-.5f; c->markDirty(); }
        }
        PxU32 status=0;
        if(!scene->simulate(1.f/64.f) || !scene->fetchResults(true,&status) || status) { ok=false; break; }
        PxVec3 f,t;
        c->getForce(f,t);
        if(events.breaks!=unsigned(breaks) || c->getFlags().isSet(PxConstraintFlag::eBROKEN)!=breaks) ok=false;
#ifndef TEST_CUDA
        if(direct)
        {
            auto* dj=static_cast<PxD6Joint*>(j);
            sceneread::Results values={};
            for(unsigned k=0;k<sceneread::count;++k)
                values.nodes[k]=(extra && k%2?extra:dj)->getGPUIndex();
            if(!client.read(context,*scene,values,i%2!=0,false,3)) return false;
            for(unsigned k=0;k<sceneread::count;++k)
                if(!scened6::check(values,k,*(extra && k%2?extra:dj),3,breaks && i!=0)) return false;
        }
#endif
        if(!events.valid || (loaded && !events.found)) ok=false;
        if(std::fprintf(trace,"extjoint %u %u %u %u %u %u %u %u",unsigned(tgs),mode,i,events.breaks,
                        events.found,events.persist,events.lost,custom.calls.load())<0) ok=false;
        const PxTransform x=link->getGlobalPose(),y=other?other->getGlobalPose():PxTransform(PxIdentity);
        for(PxVec3 v:{x.p,link->getLinearVelocity(),link->getAngularVelocity(),f,t,y.p,
                      other?other->getLinearVelocity():PxVec3(0),other?other->getAngularVelocity():PxVec3(0)})
            if(!v.isFinite() || std::fprintf(trace," %.9g %.9g %.9g",v.x,v.y,v.z)<0) ok=false;
        for(PxQuat q:{x.q,y.q})
            if(!q.isUnit() || std::fprintf(trace," %.9g %.9g %.9g %.9g",q.x,q.y,q.z,q.w)<0) ok=false;
        if(std::fputc('\n',trace)==EOF) ok=false;
    }
    if(!ok) std::printf("ext joint failed %d %u events %u\n",int(tgs),mode,events.breaks);
    if(extra) extra->release();
    if(support) support->release();
    if(j) j->release();
    else { c->release(); if(!custom.released || !custom.calls) ok=false; }
    if(second) second->release();
    else if(other && !sibling) other->release();
    tree->release();
    material->release();
    scene->release();
    return ok;
}

// Each tree has 16 dedicated world-joint slots. Additional constraints
// use dynamic colors, folded here into two physical solver partitions.
static bool jointFan(PxPhysics& physics,DeviceContext& context,bool tgs,unsigned count,FILE* trace)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.gravity=PxVec3(0,-9.81f,0);
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.gpuMaxNumPartitions=2;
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
    auto* material=physics.createMaterial(0,0,0);
    if(!material) return false;
    auto* shape=physics.createShape(PxSphereGeometry(.25f),*material);
    auto* tree=physics.createArticulationReducedCoordinate();
    if(!shape || !tree || count>24) return false;
    auto* link=tree->createLink(nullptr,PxTransform(PxIdentity));
    if(!link || !link->attachShape(*shape) || !scene->addArticulation(*tree)) return false;
    tree->setRootLinearVelocity(PxVec3(.5f,0,0));
    tree->setRootAngularVelocity(PxVec3(0,.125f,.25f));
    shape->release();
    PxJoint* list[24]={};
    bool ok=true;
    for(unsigned k=0;k<count;k++)
    {
        PxTransform arm(PxVec3(0,.125f*float(k%3),0));
        if(k%2) list[k]=PxD6JointCreate(physics,nullptr,arm,link,arm);
        else list[k]=PxFixedJointCreate(physics,link,arm,nullptr,arm);
        if(!list[k]) return false;
    }
#ifndef TEST_CUDA
    sceneread::Client client;
    if(!client.init(context)) return false;
#endif
    for(unsigned i=0;i<6;i++)
    {
        if(i==2) { list[0]->release();list[0]=nullptr; }
        if(i==3) { list[1]->release();list[1]=nullptr; }
        if(i==4) { list[0]=PxD6JointCreate(physics,link,PxTransform(PxIdentity),nullptr,PxTransform(PxIdentity)); }
        if(i==5) { list[1]=PxFixedJointCreate(physics,nullptr,PxTransform(PxIdentity),link,PxTransform(PxIdentity)); }
        if((i>=4 && !list[0]) || (i==5 && !list[1])) return false;
        PxU32 status=0;
        if(!scene->simulate(1.f/64.f) || !scene->fetchResults(true,&status) || status) { ok=false; break; }
#ifndef TEST_CUDA
        // The order of D6 packets changes on removal. Check the mapping
        // even if the solver reuses both the graph and writeback IDs.
        sceneread::Results data={};
        std::vector<PxD6Joint*> active;
        for(auto* j:list) if(j && j->is<PxD6Joint>()) active.push_back(static_cast<PxD6Joint*>(j));
        if(!active.empty())
        {
            for(unsigned k=0;k<sceneread::count;++k) data.nodes[k]=active[k%active.size()]->getGPUIndex();
            if(!client.read(context,*scene,data,i%2==0,false,3)) return false;
            for(unsigned k=0;k<sceneread::count;++k)
                if(!scened6::check(data,k,*active[k%active.size()],3)) return false;
        }
#endif
        if(std::fprintf(trace,"jointfan %u %u %u",unsigned(tgs),count,i)<0) ok=false;
        for(PxVec3 v:{link->getGlobalPose().p,link->getLinearVelocity(),link->getAngularVelocity()})
            if(!v.isFinite() || std::fprintf(trace," %.9g %.9g %.9g",v.x,v.y,v.z)<0) ok=false;
        for(unsigned k=0;k<count;k++)
        {
            PxVec3 f(0),t(0);
            if(list[k]) list[k]->getConstraint()->getForce(f,t);
            for(PxVec3 v:{f,t}) if(!v.isFinite() || std::fprintf(trace," %.9g %.9g %.9g",v.x,v.y,v.z)<0) ok=false;
        }
        if(std::fputc('\n',trace)==EOF) ok=false;
    }
    for(unsigned k=0;k<count;k++) if(list[k])list[k]->release();
    tree->release();
    material->release();
    scene->release();
    return ok;
}

static bool externalJoints(PxPhysics& physics,DeviceContext& context,FILE* trace)
{
    for(bool tgs:{false,true})
        for(unsigned count:{3u,16u,17u,19u,24u}) if(!jointFan(physics,context,tgs,count,trace)) return false;
    for(bool tgs:{false,true})
        for(unsigned mode=0;mode<48;++mode)
            if((mode<16 || (mode&2) || mode>=32) && !extJoint(physics,context,tgs,mode,trace)) return false;
    return true;
}
}
