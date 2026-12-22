// SPDX-License-Identifier: Apache-2.0
#pragma once

// Reconstruct the input graph of the dense cyclic pair tests in insertion
// order. Only geometry and historical offsets come from the fixture. The
// graph has no solver lanes, partitions, output links or padded entries.
bool denseIslandRoutes(const regression::PrepCase& c,vk::TgsPartitionPlan& plan,
                       std::vector<vk::TgsManifold>& compact)
{
    const unsigned width=unsigned(c.ends.size()),pairs=c.p.bodies/2,slabs=c.p.slabs;
    const unsigned stride=(pairs+31)/32*32,n=pairs*width*slabs;
    std::vector<PxsContactManager> managers;
    std::vector<PxsContactManager*> slots;
    std::vector<PxsContactManagerOutput> outputs(n);
    std::vector<PxNodeIndex> nodes;
    std::vector<unsigned> mapping,geometry;
    IG::SimpleIslandManager graph(true,true,0);
    vk::RigidPartition partition(graph);
    managers.reserve(n);
    for(unsigned i=0;i<c.p.bodies;++i)
    {
        nodes.push_back(graph.addNode(true,false,IG::Node::eRIGID_BODY_TYPE,nullptr));
        mapping.push_back(c.p.start+i);
    }
    for(unsigned s=0;s<slabs;++s)
    for(unsigned k=0;k<width;++k)
    for(unsigned i=0;i<pairs;++i)
    {
        const auto slot=unsigned(managers.size());
        const auto source=(k*slabs+s)*stride+i;
        const auto& in=c.manifolds[source];
        geometry.push_back(source);
        managers.emplace_back(slot);
        slots.push_back(&managers.back());
        auto& u=slots.back()->getWorkUnit();
        u.mFlags=PxcNpWorkUnitFlag::eDYNAMIC_BODY0 | PxcNpWorkUnitFlag::eDYNAMIC_BODY1 |
                 PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT;
        if((in.flags&4) && !(in.flags&2)) u.mFlags|=PxcNpWorkUnitFlag::eDISABLE_STRONG_FRICTION;
        u.mNpIndex=slot<<7;
        u.mStatusFlags=PxcNpWorkUnitStatusFlag::eHAS_TOUCH;
        u.mRestDistance=in.material.x;
        u.mTorsionalPatchRadius=in.torsionRadius;
        u.mMinTorsionalPatchRadius=in.minRadius;
        outputs[slot].nbPatches=1;
        graph.addContactManager(slots.back(),nodes[2*i],nodes[2*((i+k)%pairs)+1],nullptr,
                                IG::Edge::eCONTACT_MANAGER);
    }
    graph.firstPassIslandGen();
    for(auto* cm:slots) graph.setEdgeConnected(cm->getWorkUnit().mEdgeIndex,IG::Edge::eCONTACT_MANAGER);
    graph.secondPassIslandGen();
    const vk::PartitionBucket bucket={slots.data(),outputs.data(),n};
    vk::ContactEvents empty;
    if(!partition.update(empty,&bucket,1) || !partition.plan(plan,width) || partition.size()!=n ||
       plan.count()!=n || plan.batches()*192!=c.p.averageBase || plan.slabs()!=slabs ||
       plan.partitions()!=width || !std::equal(c.ends.begin(),c.ends.end(),plan.ends())) return false;
    const auto& data=*graph.getAccurateIslandSim().mGpuData;
    for(unsigned j=0;j<n;++j)
    {
        const auto* e=data.getFirstPartitionEdge(slots[j]->getWorkUnit().mEdgeIndex);
        const auto& in=c.manifolds[geometry[j]];
        PxContactPatch patch={};
        patch.mMassModification={in.scales.x,in.scales.y,in.scales.z,in.scales.w};
        patch.nbContacts=PxU8(in.count);
        patch.normal=PxVec3(in.normalRestitution.x,in.normalRestitution.y,in.normalRestitution.z);
        patch.restitution=in.normalRestitution.w;
        patch.staticFriction=in.material.y;
        patch.dynamicFriction=in.material.z;
        patch.damping=in.material.w;
        if(in.flags&2) patch.internalFlags|=PxContactPatch::eHAS_TARGET_VELOCITY;
        if(in.flags&8) patch.materialFlags|=PxMaterialFlag::eDISABLE_FRICTION;
        if(in.flags&16) patch.materialFlags|=PxMaterialFlag::eCOMPLIANT_ACCELERATION_SPRING;
        vk::TgsManifold m={};
        if(!e || !partition.route(*e,mapping.data(),unsigned(mapping.size()),c.p.start,c.p.bodies,m,&patch))
            return false;
        m.firstPoint=in.firstPoint;
        m.firstPrevious=in.firstPrevious;
        m.previousCount=in.previousCount;
        m.patchIndex=in.patchIndex;
        m.writeback=in.writeback;
        m.firstRow=PX_MAX_U32;
        compact.push_back(m);
    }
    return true;
}

// Real SDK speculative/accurate graphs. Each group contains a high-degree
// dynamic hub, a kinematic and static contacts, plus independent leaves.
struct ContactIslands
{
    IG::SimpleIslandManager islands{true,true,0};
    vk::RigidPartition partition{islands};
    std::vector<unsigned> mapping;
    PxNodeIndex hub,platform;
    unsigned frames=0;
    PxNodeIndex node(bool kinematic=false)
    {
        auto index=islands.addNode(true,kinematic,IG::Node::eRIGID_BODY_TYPE,nullptr);
        mapping.push_back(kinematic ? 1u : 2u+index.index());
        return index;
    }
    void insert(PxsContactManager& cm,unsigned i)
    {
        if(!i) platform=node(true);
        if(i%192==0) hub=node();
        auto leaf=node();
        const auto target=i%6==1 ? PxNodeIndex() : i%6==4 ? platform : hub;
        if(i%9==0) cm.getWorkUnit().mFlags|=PxcNpWorkUnitFlag::eFORCE_THRESHOLD;
        // Leave an unconnected speculative pair between every two real
        // edges. Neither the manager slot nor its sparse index is an edge.
        islands.addContactManager(nullptr,leaf,PxNodeIndex(),nullptr,IG::Edge::eCONTACT_MANAGER);
        islands.addContactManager(&cm,leaf,target,nullptr,IG::Edge::eCONTACT_MANAGER);
    }
    bool step(vk::ContactEvents& events,const std::vector<PxsContactManager*>& slots,
              PxsContactManagerOutput* outputs,const PxBitMap& changed,const PxBitMap& expected)
    {
        islands.firstPassIslandGen();
        for(auto* cm:slots)
        {
            const auto& u=cm->getWorkUnit();
            if((u.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE) || (frames && !changed.boundedTest(cm->getIndex())))
                continue;
            if(cm->getTouchIdx()==1) islands.setEdgeConnected(u.mEdgeIndex,IG::Edge::eCONTACT_MANAGER);
            else islands.setEdgeDisconnected(u.mEdgeIndex);
        }
        islands.secondPassIslandGen();
        const auto& sim=islands.getAccurateIslandSim();
        const auto& data=*sim.mGpuData;
        const vk::PartitionBucket bucket={slots.data(),outputs,unsigned(slots.size())};
        if(!partition.update(events,&bucket,1)) return false;
        vk::TgsPartitionPlan plan;
        if(!partition.plan(plan,8)) return false;
        std::vector<unsigned> degrees(mapping.size());
        std::vector<PxBitMap> used(mapping.size());
        std::vector<PxBitMap> lanes(plan.slabs()*8);
        unsigned count=0,statics=0,maxPart=0;
        for(auto* cm:slots)
        {
            const auto& u=cm->getWorkUnit();
            const auto id=u.mEdgeIndex;
            auto* e=data.getFirstPartitionEdge(id);
            if(bool(expected.boundedTest(id))!=bool(e) || bool(data.mActiveContactEdges.boundedTest(id))!=bool(e))
                return false;
            if(!e) continue;
            if(e->mNextPatch || !e->isContact() || e->getEdgeIndex()!=id ||
               bool(e->hasThreshold())!=bool(u.mFlags&PxcNpWorkUnitFlag::eFORCE_THRESHOLD) ||
               data.getEdgeNodeIndexPtr()[e->mUniqueIndex]!=u.mNpIndex) return false;
            vk::TgsManifold m={};
            if(!partition.route(*e,mapping.data(),unsigned(mapping.size()),2,unsigned(mapping.size()),m) ||
               m.manager!=(u.mNpIndex>>7) || m.flags!=unsigned(e->hasThreshold()!=0)) return false;
            ++degrees[e->mNode0.index()];
            if(e->mNode1.isValid()) ++degrees[e->mNode1.index()];
            ++count;
            if(m.partition==PX_MAX_U32)
            {
                if(m.entry || m.bodyB>=2 || !e->isSpecialHandled()) return false;
                ++statics;
                continue;
            }
            maxPart=std::max(maxPart,m.partition+1);
            if(m.partition>=lanes.size() || lanes[m.partition].boundedTest(m.entry) ||
               !lanes[m.partition].growAndSet(m.entry)) return false;
            for(auto index:{e->mNode0.index(),e->mNode1.index()})
                if(used[index].boundedTest(m.partition) || !used[index].growAndSet(m.partition)) return false;
        }
        for(unsigned i=0;i<mapping.size();++i)
            if(partition.interactions(i)!=degrees[i]) return false;
        if(!frames && slots.size()>1500 && maxPart<33) return false;
        ++frames;
        return partition.size()==count && partition.staticCount()==statics && plan.count()==count-statics &&
               plan.slabs()==std::max(1u,(maxPart+7)/8);
    }
};

struct InlineIslands : PxCpuDispatcher
{
    struct End : PxLightCpuTask
    {
        bool done=false;
        void run() override { done=true; }
        const char* getName() const override { return "Island completion"; }
    };
    PxTaskManager* tasks=PxTaskManager::createTaskManager(PxGetFoundation().getErrorCallback(),this);
    ~InlineIslands() override { if(tasks) tasks->release(); }
    unsigned getWorkerCount() const override { return 0; }
    void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
    bool finish(IG::SimpleIslandManager& graph)
    {
        if(!tasks) return false;
        End end;
        end.setContinuation(*tasks,nullptr);
        graph.thirdPassIslandGen(&end);
        end.removeReference();
        return end.done;
    }
};

bool testSleepingContacts()
{
    auto fail=[](int line) { std::fprintf(stderr,"Island lifecycle failed at line %d\n",line); return false; };
    PxsContactManager cm(12);
    auto& u=cm.getWorkUnit();
    u.mStatusFlags=PxcNpWorkUnitStatusFlag::eHAS_TOUCH;
    u.mNpIndex=0;
    u.mTorsionalPatchRadius=u.mMinTorsionalPatchRadius=0;
    PxsContactManager* slots[]={&cm};
    PxsContactManagerOutput output={};
    output.nbPatches=3;
    const vk::PartitionBucket bucket={slots,&output,1};
    vk::ContactEvents empty;
    InlineIslands dispatcher;
    IG::SimpleIslandManager graph(true,true,0);
    vk::RigidPartition partition(graph);
    auto& sim=graph.getAccurateIslandSim();
    auto& data=*sim.mGpuData;
    const auto a=graph.addNode(true,false,IG::Node::eRIGID_BODY_TYPE,nullptr);
    const auto b=graph.addNode(true,false,IG::Node::eRIGID_BODY_TYPE,nullptr);
    const auto id=graph.addContactManager(&cm,a,b,nullptr,IG::Edge::eCONTACT_MANAGER);
    graph.firstPassIslandGen();
    graph.setEdgeConnected(id,IG::Edge::eCONTACT_MANAGER);
    graph.secondPassIslandGen();
    if(!partition.update(empty,&bucket,1) || partition.size()!=3 || partition.interactions(a.index())!=1)
        return fail(__LINE__);
    auto* head=data.getFirstPartitionEdge(id);
    if(!head || !head->mNextPatch || !head->mNextPatch->mNextPatch) return fail(__LINE__);
    vk::TgsBodySlot active[3]={};
    if(partition.gather(active,2,1,2) || !partition.gather(active,3,1,2) ||
       active[0].node!=PX_MAX_U32 || active[1].interactions!=1 || active[2].interactions!=1) return fail(__LINE__);
    vk::TgsManifold m={};
    u.mFlags|=PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT;
    u.setDominance1(0);
    PxContactPatch patch={};
    patch.nbContacts=2;
    patch.mMassModification={0.25f,0.5f,1,1};
    auto route=[&](const PxContactPatch* p) {
        return partition.route(*head,partition.solverIndices(),partition.nodeCount(),1,2,m,p);
    };
    if(route(nullptr) || !route(&patch) || m.flags || m.count!=2 || m.scales.x!=0.25f ||
       m.scales.y!=0.5f || m.scales.z || m.scales.w) return fail(__LINE__);
    patch.internalFlags=PxContactPatch::eHAS_TARGET_VELOCITY;
    if(!route(&patch) || m.flags!=6) return fail(__LINE__);
    patch.internalFlags=PxContactPatch::eREGENERATE_PATCHES;
    if(route(&patch)) return fail(__LINE__);
    patch.internalFlags=PxContactPatch::eFORCE_NO_RESPONSE;
    if(!route(&patch) || m.count) return fail(__LINE__);
    u.setDominance1(1);
    u.mFlags=0;
    PartitionEdge foreign(id);
    data.setFirstPartitionEdge(id,&foreign);
    if(partition.update(empty,&bucket,1,&id,1) || data.getFirstPartitionEdge(id)!=&foreign) return fail(__LINE__);
    data.setFirstPartitionEdge(id,head);
    output.nbPatches=1;
    vk::PartitionBucket invalid=bucket;
    invalid.count=0;
    if(partition.update(empty,&invalid,1,&id,1) || partition.size()!=3 || data.getFirstPartitionEdge(id)!=head ||
       !partition.update(empty,&bucket,1,&id,1) || partition.size()!=1 || data.getFirstPartitionEdge(id)->mNextPatch)
        return fail(__LINE__);

    u.mFrictionPatchCount=1;
    graph.putNodeToSleep(a);
    graph.putNodeToSleep(b);
    if(!dispatcher.finish(graph) || sim.getNbDeactivatingEdges(IG::Edge::eCONTACT_MANAGER)!=1 ||
       !partition.update(empty,&bucket,1) || partition.size() || output.prevPatches!=1 ||
       u.mFrictionPatchCount || data.getFirstPartitionEdge(id) || !graph.isEdgeConnected(id))
    {
        std::fprintf(stderr,"Island sleep failed, active %u sleeping %u patches %u\n",
            sim.getNbActiveEdges(IG::Edge::eCONTACT_MANAGER),sim.getNbDeactivatingEdges(IG::Edge::eCONTACT_MANAGER),
            partition.size());
        return fail(__LINE__);
    }
    graph.activateNode(a);
    graph.firstPassIslandGen();
    graph.secondPassIslandGen();
    if(!partition.update(empty,&bucket,1) || partition.size()!=1 || !data.getFirstPartitionEdge(id) ||
       !sim.getNode(b).isActive() || partition.interactions(b.index())!=1) return fail(__LINE__);
    u.mFlags=PxcNpWorkUnitFlag::eDISABLE_RESPONSE;
    if(!partition.update(empty,&bucket,1,&id,1) || partition.size() || !graph.isEdgeConnected(id)) return fail(__LINE__);
    u.mFlags=PxcNpWorkUnitFlag::eFORCE_THRESHOLD;
    if(!partition.update(empty,&bucket,1,&id,1) || partition.size()!=1 ||
       !data.getFirstPartitionEdge(id)->hasThreshold()) return fail(__LINE__);
    graph.clearEdgeRigidCM(id);
    if(data.getNbDestroyedPartitionEdges()!=1 || !partition.update(empty,&bucket,1) ||
       data.getNbDestroyedPartitionEdges() || partition.size() || partition.interactions(a.index())) return fail(__LINE__);
    graph.removeConnection(id);
    if(!dispatcher.finish(graph)) return fail(__LINE__);
    // Reuse the same handle for a different pair. The old partition slot
    // must not leak its old type, threshold flag or second endpoint.
    u.mFlags=0;
    const auto reused=graph.addContactManager(&cm,b,PxNodeIndex(),nullptr,IG::Edge::eCONTACT_MANAGER);
    if(reused!=id) return fail(__LINE__);
    graph.firstPassIslandGen();
    graph.setEdgeConnected(reused,IG::Edge::eCONTACT_MANAGER);
    graph.secondPassIslandGen();
    // B was woken via A, then detached while still sleep-ready. A static
    // connection alone does not wake B. No stale edge may be resurrected.
    if(!partition.update(empty,&bucket,1) || partition.size() || data.getFirstPartitionEdge(reused) ||
       data.mActiveContactEdges.boundedTest(reused) || sim.getNode(b).isActive() ||
       !partition.gather(active,3,1,1) || partition.solverIndices()[b.index()]!=PX_MAX_U32)
        return fail(__LINE__);
    if(!dispatcher.finish(graph)) return fail(__LINE__);
    graph.activateNode(b);
    graph.firstPassIslandGen();
    graph.secondPassIslandGen();
    if(!partition.update(empty,&bucket,1)) return fail(__LINE__);
    if(partition.size()!=1 || partition.staticCount()!=1)
    {
        std::fprintf(stderr,"Reused edge %u active=%u activeBodies=%u patches=%u static=%u\n",reused,
            unsigned(data.mActiveContactEdges.boundedTest(reused)),sim.getNbActiveNodes(IG::Node::eRIGID_BODY_TYPE),
            partition.size(),partition.staticCount());
        return fail(__LINE__);
    }
    if(!partition.gather(active,3,1,2)) return fail(__LINE__);
    if(active[partition.solverIndices()[b.index()]].staticTouches!=1) return fail(__LINE__);
    if(!data.getFirstPartitionEdge(reused) || data.getFirstPartitionEdge(reused)->hasThreshold() ||
       data.getFirstPartitionEdge(reused)->mNode1.isValid()) return fail(__LINE__);
    graph.removeConnection(reused);
    graph.firstPassIslandGen();
    graph.secondPassIslandGen();
    if(!partition.update(empty,&bucket,1) || partition.size() || data.getNbDestroyedPartitionEdges()) return fail(__LINE__);
    std::printf("Island partition: patch shrink, modification, filtering, sleep, wake, destruction and reuse checked\n");
    return true;
}
