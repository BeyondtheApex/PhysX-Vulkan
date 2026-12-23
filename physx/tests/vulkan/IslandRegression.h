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
    const unsigned staticStart=c.p.averageBase/192*32,statics=unsigned(c.manifolds.size())-staticStart;
    std::vector<PxsContactManagerOutput> outputs(n+statics);
    std::vector<Dy::Constraint> joints(c.jointInputs.size());
    std::vector<unsigned> jointEdges,jointGeometry;
    std::vector<PxNodeIndex> nodes;
    std::vector<unsigned> mapping,geometry;
    IG::SimpleIslandManager graph(true,true,0);
    vk::RigidPartition partition(graph);
    managers.reserve(n+statics);
    for(unsigned i=0;i<c.p.bodies;++i)
    {
        nodes.push_back(graph.addNode(true,false,IG::Node::eRIGID_BODY_TYPE,nullptr));
        mapping.push_back(c.p.start+i);
    }
    auto addContact=[&](unsigned source,PxNodeIndex a,PxNodeIndex b) {
        const auto slot=unsigned(managers.size());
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
        graph.addContactManager(slots.back(),a,b,nullptr,IG::Edge::eCONTACT_MANAGER);
    };
    for(unsigned s=0;s<slabs;++s)
    for(unsigned k=0;k<width;++k)
    for(unsigned i=0;i<pairs;++i)
        addContact((k*slabs+s)*stride+i,nodes[2*i],nodes[2*((i+k)%pairs)+1]);
    for(unsigned i=staticStart;i<c.manifolds.size();++i)
    {
        const auto& m=c.manifolds[i];
        if(m.bodyB!=0 || m.bodyA<c.p.start || m.bodyA>=c.p.start+c.p.bodies) return false;
        const auto a=nodes[m.bodyA-c.p.start];
        if(m.flags&vk::TgsJointHeader::Joint)
        {
            auto& joint=joints[m.jointIndex];
            joint.index=m.jointIndex;
            jointEdges.push_back(graph.addConstraint(&joint,a,PxNodeIndex(),nullptr));
            jointGeometry.push_back(i);
        }
        else addContact(i,a,PxNodeIndex());
    }
    graph.firstPassIslandGen();
    for(auto* cm:slots) graph.setEdgeConnected(cm->getWorkUnit().mEdgeIndex,IG::Edge::eCONTACT_MANAGER);
    graph.secondPassIslandGen();
    const vk::PartitionBucket bucket={slots.data(),outputs.data(),unsigned(slots.size())};
    vk::ContactEvents empty;
    if(!partition.update(empty,&bucket,1) || !partition.plan(plan,width ? width : 1) ||
       partition.size()!=n+statics || partition.staticCount()!=statics ||
       plan.count()!=n || plan.batches()*192!=c.p.averageBase || plan.slabs()!=slabs ||
       plan.partitions()!=width || !std::equal(c.ends.begin(),c.ends.end(),plan.ends())) return false;
    const auto& data=*graph.getAccurateIslandSim().mGpuData;
    for(unsigned j=0;j<jointEdges.size();++j)
    {
        const auto* e=data.getFirstPartitionEdge(jointEdges[j]);
        const auto& in=c.manifolds[jointGeometry[j]];
        vk::TgsManifold m={};
        if(!e || !partition.routeJoint(*e,mapping.data(),unsigned(mapping.size()),c.p.start,c.p.bodies,
                                       in.jointIndex,in.count,m)) return false;
        compact.push_back(m);
    }
    for(unsigned j=0;j<slots.size();++j)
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

// Consume routes from the real graph. Geometry and the single ordinary
// solver row are fixtures. The graph determines every extended endpoint,
// ordinal, partition, physical group and dedicated range.
bool solveLinkIsland(vk::Context& ctx, const vk::RigidPartition& partition,
                     const vk::RigidPartition::LinkPlan& plan,const vk::TgsPartitionPlan& rigid,
                     const PartitionEdge& ordinary,const std::vector<PxU32>& mapping,
                     PxU32 firstTree,PxU32 secondTree,unsigned mode,PxU32 stride,std::vector<float>& result,bool history=false)
{
    using namespace regression::articulation;
    using namespace physx::vk;
    Batch b(mode);
    ArticulationInertia pass(ctx);
    TgsBodies scene(ctx);
    DeviceBatch gpu(pass),ext(pass),rb(pass),feedback(pass);
    if(!pass.init() || !scene.init() || !gpu.init(b) || b.trees.size()!=12 ||
       rigid.count()!=1 || rigid.batches()!=1 || plan.ends.empty()) return false;
    const PxU32 nb=4,nt=PxU32(b.trees.size()),nl=PxU32(b.links.size()),nd=PxU32(b.dofs.size());
    const PxU32 np=PxU32(b.requests.size()),nc=plan.ids.size(),ns=nt*plan.slabs;
    std::vector<RigidPartition::LinkRange> ranges(mapping.size());
    for(PxU32 i=0;i<2;++i)
    {
        const auto& tree=b.trees[5+i];
        ranges[i?secondTree:firstTree]={tree.first,tree.count};
    }
    auto route=[&](const PartitionEdge& e,TgsManifold& m)
    {
        return partition.route(e,mapping.data(),PxU32(mapping.size()),2,2,m,nullptr,ranges.data(),plan.width);
    };
    ContactCases cases(b,true);
    cases.bodies.push_back(cases.bodies[ContactCases::dynamicId]);
    cases.patches.resize(nc);
    cases.anchors.assign(nc,{});
    const PxU32 points=nc*stride;
    cases.points.resize(points);
    std::memset(cases.points.data(),0xff,points*sizeof(cases.points[0]));
    for(PxU32 i=0;i<nc;++i)
    {
        auto& m=cases.patches[i];
        const auto* edge=partition.linkEdge(plan.ids[i]);
        m={};
        if(!edge || !route(*edge,m)) return false;
        m.count=1;
        m.firstPoint=stride*i;
        m.firstRow=(stride+4)*i;
        const float sign=(partition.patchIndex(plan.ids[i])&1)?-1.f:1.f;
        m.normalRestitution={2*sign/7,-3*sign/7,6*sign/7,0};
        m.material={0,.7f,.5f,0};
        if(!history) m.flags|=8;
        m.writeback=m.patchIndex=nc-1-i;
        const auto at=b.links[PxMax(m.bodyA,m.bodyB)-nb].position;
        cases.points[m.firstPoint]={{at.x+.0625f,at.y-.125f,at.z+.05f,-.03f-.005f*float(i%7)},{0,0,0,.125f}};
    }
    const PxU32 slots=2*plan.slabs,base=192,output=base+96*((slots+31)/32);
    const auto head=pass.bytes(nt,nl,nd,b.local,np,b.pathCells,true,true,true);
    ArticulationInertia::ContactHistory store={feedback.banks,0,0,0,0,nc,nc,.04f,.025f};
    if(history)
    {
        if(!feedback.banks.create(ctx,store.bytes(nc),true)) return false;
        std::memset(feedback.banks.mapped,0xff,size_t(feedback.banks.size));
    }
    if(!ext.joints.create(ctx,pass.contactInputBytes(nl,nb,nc,points),true) ||
       !ext.scratch.create(ctx,head+pass.contactBytes(nc,points,nl,nt)+(history?store.claimBytes():0),true) ||
       !ext.links.create(ctx,(output+3*nb)*sizeof(Vec),true) ||
       !ext.dofs.create(ctx,slots*sizeof(PxU32),true) ||
       !ext.queries.create(ctx,pass.contactActiveBytes(nb,nt,plan.slabs),true) ||
       !ext.banks.create(ctx,pass.contactWorkBytes(nb,nc,ns,nt,true),true) ||
       !ext.ranges.create(ctx,nt*sizeof(ImpulseRange)+ns*sizeof(ImpulseSlab),true)) return false;
    auto* dst=static_cast<unsigned char*>(ext.joints.mapped);
    auto append=[&](const auto& items)
    {
        const size_t bytes=items.size()*sizeof(items[0]);
        std::memcpy(dst,items.data(),bytes);
        dst+=bytes;
    };
    append(cases.bodies); append(cases.properties); append(cases.patches); append(cases.points); append(cases.anchors);
    ArticulationInertia::RigidPool pool={ext.links,ext.dofs,{2,2,nt,plan.slabs,base,output,4},
        plan.ends.begin(),plan.ends.size(),plan.width,true,true};
    ArticulationInertia::ContactSetup contacts={ext.joints,nb,nc,points,cases.bounce,cases.bias,&ext.banks,
        &ext.queries,plan.slabs,&pool,plan.staticCount,plan.selfCount,stride==1?0u:stride};
    ArticulationInertia::JointSetup setup={gpu.joints,b.stepDt,b.tgs,true,true,&gpu.banks};
    if(history) contacts.history=&store;
    setup.contacts=&contacts;
    setup.externalImpulses=&ext.ranges;
    setup.slabs=ns;
    if(!pass.prepare(nt,nl,nd,b.gravityDt,b.substeps,b.local,gpu.ranges,gpu.links,gpu.dofs,
                     ext.scratch,&gpu.queries,np,b.pathCells,&setup)) return false;
    ContactStream stream={rb.links,1,rigid.partitions(),rigid.ends()};
    const auto& layout=pool.layout;
    if(!rb.links.create(ctx,32*sizeof(TgsContactPatch)+sizeof(TgsContactRow),true) ||
       !rb.dofs.create(ctx,ext.dofs.size,true) || !rb.banks.create(ctx,nb*sizeof(TgsBodyData),true) ||
       !rb.scratch.create(ctx,TgsBodies::statusBytes(layout,&stream),true)) return false;
    std::memset(rb.links.mapped,0,size_t(rb.links.size));
    std::memset(rb.dofs.mapped,0xff,size_t(rb.dofs.size));
    std::memset(rb.banks.mapped,0,size_t(rb.banks.size));
    auto* patches=static_cast<TgsContactPatch*>(rb.links.mapped);
    for(unsigned i=1;i<32;++i) patches[i].bodyA=PX_MAX_U32;
    auto* refs=static_cast<PxU32*>(rb.dofs.mapped);
    TgsManifold m={};
    if(!route(ordinary,m) || m.partition!=0 || m.entry!=0) return false;
    auto& h=patches[0];
    h.bodyA=m.bodyA; h.bodyB=m.bodyB;
    h.outA=base; h.outB=base+plan.slabs;
    refs[0]=0; refs[plan.slabs]=96;
    h.normalCount=1; h.normal={1,0,0,0};
    h.mass={.5f,.5f,1,1}; h.bias={-10,0,cases.bias,0};
    auto& row=*reinterpret_cast<TgsContactRow*>(patches+32);
    row.responseA=row.responseB=.5f;
    if(b.tgs) { row.rb.w=cases.target; row.maxImpulse=cases.cap; }
    else { row.ra.w=row.separation=row.maxImpulse=cases.target; row.rb.w=cases.cap; }
    auto* bodies=static_cast<TgsBodyData*>(rb.banks.mapped);
    for(PxU32 i=0;i<nb;++i)
    {
        bodies[i].rotation.w=bodies[i].deltaScale.w=1;
        bodies[i].inertia0.x=bodies[i].inertia1.y=bodies[i].inertia2.z=1;
    }
    const ArticulationIterations schedule={&pass,b.tgs?.7f:.8f,b.tgs,b.substeps,mode>=12};
    if(!scene.begin()) return false;
    pass.record(scene.cmd);
    if(!scene.initialize(layout,ext.links,rb.dofs,ext.queries,rb.banks,rb.scratch,
                         {0,0,0,b.stepDt},1.f/b.gravityDt.w,&stream,nullptr,nullptr,&pass)) return false;
    const auto* headers=reinterpret_cast<const ContactPatch*>(static_cast<unsigned char*>(ext.scratch.mapped)+head);
    const auto* rows=reinterpret_cast<const ContactRow*>(headers+nc);
    std::vector<bool> loaded(nc);
    const bool inspect=history && stride==1;
    if(inspect)
    {
        for(unsigned it=0;it<6;++it)
        {
            const bool velocity=it>=4;
            const float elapsed=b.tgs?b.stepDt*float(PxMin(4u,it)):0.f;
            const bool friction=b.tgs || it!=0;
            if(!velocity && b.substeps) scene.accelerate();
            if(!schedule.beforeContacts(scene.cmd,elapsed,velocity) || !pass.recordOutputVelocity(scene.cmd) ||
               !scene.solveMixedContacts(elapsed,velocity,friction) ||
               !schedule.afterContacts(scene.cmd,elapsed,velocity,it==3,friction)) return false;
            scene.propagate(velocity);
            if(it==3) scene.writeBack();
            if(!scene.finish() || *static_cast<PxU32*>(ext.scratch.mapped) ||
               *static_cast<PxU32*>(rb.scratch.mapped)) return false;
            for(PxU32 i=0;i<nc;++i)
            {
                if(headers[i].data.firstRow!=(stride+4)*i) return false;
                const auto f=rows[headers[i].data.firstRow].data.impulse;
                if(!std::isfinite(f) || f<0 || f>.125f) return false;
                if(f!=0) loaded[i]=true;
            }
            if(!scene.begin()) return false;
        }
        if(!pass.recordContactReports(scene.cmd)) return false;
    }
    else if(!scene.solveContactIsland(4,2,b.substeps,&schedule)) return false;
    if(!pass.recordOutputVelocity(scene.cmd) || !scene.finish() || *static_cast<PxU32*>(ext.scratch.mapped) ||
       *static_cast<PxU32*>(rb.scratch.mapped)) return false;
    unsigned active[3]={},released=0;
    for(PxU32 i=0;i<nc;++i)
    {
        const auto& patch=headers[i].data;
        if(patch.normalCount!=1 || patch.firstRow!=(stride+4)*i) return false;
        const float f=rows[patch.firstRow].data.impulse;
        if(!std::isfinite(f)) return false;
        if(history)
        {
            const auto* current=static_cast<const TgsFrictionCache*>(feedback.banks.mapped);
            const auto* normal=reinterpret_cast<const float*>(current+nc);
            unsigned count;
            std::memcpy(&count,normal+nc+13*(nc-1-i)+12,4);
            if(current[i].count!=1 || current[i].broken!=patch.broken || count!=1 ||
               normal[nc-1-i]!=f || patch.frictionCount!=2) return false;
            if(i>=plan.ends.back() && i<nc-plan.staticCount && f==0)
            {
                if(!patch.broken || rows[patch.firstRow+1].data.impulse!=0 ||
                   rows[patch.firstRow+2].data.impulse!=0) return false;
                if(loaded[i]) ++released;
            }
            result.push_back(float(patch.broken));
            result.push_back(rows[patch.firstRow+1].data.impulse);
            result.push_back(rows[patch.firstRow+2].data.impulse);
        }
        result.push_back(f);
        if(f!=0) ++active[i<plan.ends.back()?0:i<nc-plan.staticCount?1:2];
    }
    const auto plane=pass.bytes(nt,nl,nd,b.local,np,0,true)+nl*(sizeof(SolverLink)+sizeof(SolverFeedback))+nd*sizeof(Vec);
    const auto* speeds=reinterpret_cast<const float*>(static_cast<unsigned char*>(ext.scratch.mapped)+plane);
    for(PxU32 i=0;i<nl*(b.tgs?16u:8u);++i)
    {
        if(!std::isfinite(speeds[i])) return false;
        result.push_back(speeds[i]);
    }
    result.push_back(row.impulse);
    std::printf("Link island GPU mode %u stride %u history %d: %u dynamic, %u self, %u static nonzero, rigid %.7g\n",
                mode,stride,int(history),active[0],active[1],active[2],double(row.impulse));
    if(inspect) std::printf("Self released: %u of %u final zero\n",released,plan.selfCount-active[1]);
    const unsigned expectedSelf=!history || b.tgs ? plan.selfCount : (schedule.split?30u:29u);
    return (!inspect || released+active[1]==plan.selfCount) && active[0] && active[1]==expectedSelf &&
           active[2] && std::isfinite(row.impulse) && row.impulse!=0;
}

// Exercise the SDK island graph with true node+link handles, including
// overflow of both dedicated lists. No precomputed solver routing.
bool testLinkIslands(vk::Context& ctx)
{
    auto fail=[](int line) { std::fprintf(stderr,"Link island failed at line %d\n",line); return false; };
    constexpr PxU32 count=7;
    std::vector<PxsContactManager> managers;
    managers.reserve(count);
    PxsContactManager* slots[count];
    PxsContactManagerOutput outputs[count]={};
    PxU32 edges[count];
    IG::SimpleIslandManager graph(true,true,0);
    vk::RigidPartition partition(graph,true);
    const auto a=graph.addNode(true,false,IG::Node::eRIGID_BODY_TYPE,nullptr);
    const auto b=graph.addNode(true,false,IG::Node::eRIGID_BODY_TYPE,nullptr);
    const auto k=graph.addNode(true,true,IG::Node::eRIGID_BODY_TYPE,nullptr);
    const auto t=graph.addNode(true,false,IG::Node::eARTICULATION_TYPE,nullptr);
    const auto u=graph.addNode(true,false,IG::Node::eARTICULATION_TYPE,nullptr);
    auto add=[&](PxU32 index,PxNodeIndex x,PxNodeIndex y,PxU8 patches)
    {
        managers.emplace_back(index);
        slots[index]=&managers.back();
        auto& w=slots[index]->getWorkUnit();
        w.mNpIndex=index<<7;
        w.mFlags=0;
        w.mStatusFlags=PxcNpWorkUnitStatusFlag::eHAS_TOUCH;
        w.mTorsionalPatchRadius=w.mMinTorsionalPatchRadius=w.mRestDistance=0;
        outputs[index].nbPatches=patches;
        edges[index]=graph.addContactManager(slots[index],x,y,nullptr,IG::Edge::eCONTACT_MANAGER);
    };
    add(0,a,b,1);
    add(1,a,PxNodeIndex(t.index(),3),1);
    add(2,PxNodeIndex(t.index(),5),PxNodeIndex(),10);
    add(3,PxNodeIndex(t.index(),2),PxNodeIndex(),8);
    add(4,PxNodeIndex(t.index(),5),PxNodeIndex(t.index(),1),35);
    add(5,PxNodeIndex(t.index(),1),PxNodeIndex(u.index(),0),1);
    add(6,PxNodeIndex(u.index(),2),k,1);
    graph.firstPassIslandGen();
    for(auto id:edges) graph.setEdgeConnected(id,IG::Edge::eCONTACT_MANAGER);
    graph.secondPassIslandGen();
    const auto& sim=graph.getAccurateIslandSim();
    const auto& data=*sim.mGpuData;
    const vk::PartitionBucket bucket={slots,outputs,count};
    vk::ContactEvents empty;
    vk::TgsPartitionPlan rigid;
    vk::RigidPartition::LinkPlan links;
    auto update=[&]() { return partition.update(empty,&bucket,1,edges,count); };
    if(!update() || partition.plan(rigid,2) || !partition.plan(rigid,2,&links) ||
       partition.size()!=57 || partition.staticCount()!=0 || rigid.count()!=1 ||
       rigid.slabs()!=4 || rigid.partitions()!=2 || links.slabs!=4 || links.width!=2 ||
       links.ends.size()!=2 || links.ends[0]!=4 || links.ends[1]!=7 || links.ids.size()!=56 ||
       links.selfCount!=32 || links.staticCount!=17) return fail(__LINE__);
    std::vector<PxU32> mapping(sim.getNbNodes(),PX_MAX_U32);
    mapping[a.index()]=2; mapping[b.index()]=3; mapping[k.index()]=1;
    std::vector<vk::RigidPartition::LinkRange> ranges(sim.getNbNodes());
    ranges[t.index()]={0,6}; ranges[u.index()]={6,3};
    auto match=[&](PxU32 i,PxU32 manager,PxU32 patch,PxU32 bodyA,PxU32 bodyB,PxU32 slab=PX_MAX_U32)
    {
        if(i>=links.ids.size()) return false;
        const PxU32 id=links.ids[i];
        const auto* edge=partition.linkEdge(id);
        vk::TgsManifold m={};
        return edge && edge->getEdgeIndex()==edges[manager] && partition.patchIndex(id)==patch &&
            bool(edge->isSpecialHandled())==(slab==PX_MAX_U32) &&
            !partition.route(*edge,mapping.data(),sim.getNbNodes(),2,2,m) &&
            partition.route(*edge,mapping.data(),sim.getNbNodes(),2,2,m,nullptr,ranges.data(),links.width) &&
            m.manager==manager && m.bodyA==bodyA && m.bodyB==bodyB && m.slab==slab;
    };
    if(!match(0,3,6,6,0,0) || !match(1,3,7,6,0,1) || !match(2,4,33,9,5,2) ||
       !match(3,5,0,5,10,3) || !match(4,1,0,2,7,0) || !match(5,4,32,9,5,1) ||
       !match(6,4,34,9,5,2)) return fail(__LINE__);
    for(PxU32 i=0;i<32;++i) if(!match(7+i,4,i,9,5)) return fail(__LINE__);
    for(PxU32 i=0;i<6;++i) if(!match(39+i,3,5-i,6,0)) return fail(__LINE__);
    for(PxU32 i=0;i<10;++i) if(!match(45+i,2,9-i,9,0)) return fail(__LINE__);
    if(!match(55,6,0,12,1)) return fail(__LINE__);
    for(unsigned mode=10;mode<=13;++mode)
    for(bool history:{false,true})
    {
        std::vector<float> packed,padded;
        const auto& ordinary=*data.getFirstPartitionEdge(edges[0]);
        if(!solveLinkIsland(ctx,partition,links,rigid,ordinary,mapping,t.index(),u.index(),mode,1,packed,history) ||
           !solveLinkIsland(ctx,partition,links,rigid,ordinary,mapping,t.index(),u.index(),mode,6,padded,history) ||
           packed!=padded) return fail(__LINE__);
    }
    ranges[t.index()].count=5;
    if(match(7,4,0,9,5)) return fail(__LINE__);
    ranges[t.index()].count=6;
    // Invalid manager binding must not publish the staged topology.
    const auto* head=data.getFirstPartitionEdge(edges[2]);
    outputs[2].nbPatches=7;
    outputs[4].nbPatches=30;
    slots[5]=slots[1];
    if(update() || partition.size()!=57 || data.getFirstPartitionEdge(edges[2])!=head ||
       !match(45,2,9,9,0)) return fail(__LINE__);
    slots[5]=&managers[5];
    if(!update() || !partition.plan(rigid,2,&links) || links.staticCount!=14 ||
       links.selfCount!=30 || links.ids.size()!=48 || !match(4,4,0,9,5) ||
       !match(34,3,5,6,0) || !match(40,2,6,9,0)) return fail(__LINE__);
    // Existing overflow remains colored. Only newly added patches can
    // claim released positions, and all surviving ordinals remain stable.
    outputs[3].nbPatches=11;
    outputs[4].nbPatches=34;
    if(!update() || !partition.plan(rigid,2,&links) || links.staticCount!=17 ||
       links.selfCount!=32 || links.ids.size()!=55 || !match(6,4,0,9,5) ||
       !match(37,4,31,9,5) || !match(38,3,10,6,0) || !match(41,3,5,6,0) ||
       !match(47,2,6,9,0)) return fail(__LINE__);
    // Remove the ordinary stream and all overflow. The remaining
    // dedicated batches must not require a dynamic task or a rigid slot.
    for(auto& out:outputs) out.nbPatches=0;
    outputs[2].nbPatches=1;
    outputs[4].nbPatches=1;
    if(!update() || !partition.plan(rigid,2,&links) || rigid.count() || !links.ends.empty() ||
       links.ids.size()!=2 || links.selfCount!=1 || links.staticCount!=1 ||
       !match(0,4,0,9,5) || !match(1,2,0,9,0)) return fail(__LINE__);
    outputs[2].nbPatches=outputs[4].nbPatches=0;
    if(!update() || partition.size() || !partition.plan(rigid,2,&links) || !links.ids.empty() ||
       links.staticCount || links.selfCount || partition.interactions(t.index()) ||
       !partition.plan(rigid,2)) return fail(__LINE__);
    std::printf("Link island: 57 patches, 4 slabs, 16 static and 32 self slots, overflow, removal and reuse passed\n");
    return true;
}

// Replay the edge insertion sequence through both island managers. The
// physical body ordering and row identifiers are inputs, all routes come
// from the partitioner, including edges which share a prescribed endpoint.
bool jointIslandRoutes(const regression::ContactCase& c,vk::TgsPartitionPlan& plan,
                       std::vector<vk::TgsManifold>& compact,unsigned width)
{
    const unsigned pairs=c.p.bodies/2,stride=(pairs+31)/32*32,n=pairs*width*c.p.slabs;
    std::vector<Dy::Constraint> joints(n);
    std::vector<PxNodeIndex> nodes(c.p.start+c.p.bodies);
    std::vector<unsigned> mapping,edges;
    IG::SimpleIslandManager graph(true,true,0);
    vk::RigidPartition partition(graph);
    for(unsigned i=1;i<nodes.size();++i)
    {
        nodes[i]=graph.addNode(true,i<c.p.start,IG::Node::eRIGID_BODY_TYPE,nullptr);
        mapping.push_back(i);
    }
    for(unsigned s=0;s<c.p.slabs;++s)
    for(unsigned k=0;k<width;++k)
    for(unsigned i=0;i<pairs;++i)
    {
        const auto& p=c.patches[(k*c.p.slabs+s)*stride+i];
        auto& joint=joints[edges.size()];
        joint.index=p.reserved0; // source job index before preprocessing
        edges.push_back(graph.addConstraint(&joint,nodes[p.bodyA],nodes[p.bodyB],nullptr));
    }
    graph.firstPassIslandGen();
    graph.secondPassIslandGen();
    vk::ContactEvents empty;
    if(!partition.update(empty,nullptr,0) || !partition.plan(plan,width) || partition.size()!=n ||
       plan.count()!=n || plan.batches()*192!=c.p.averageBase || plan.slabs()!=c.p.slabs ||
       plan.partitions()!=width || !std::equal(c.ends.begin(),c.ends.end(),plan.ends())) return false;
    const auto& data=*graph.getAccurateIslandSim().mGpuData;
    for(unsigned i=0;i<n;i++)
    {
        const auto* e=data.getFirstPartitionEdge(edges[i]);
        const unsigned job=joints[i].index;
        vk::TgsManifold m={};
        if(!e || !partition.routeJoint(*e,mapping.data(),unsigned(mapping.size()),c.p.start,c.p.bodies,
                                       job,c.jointInputs[job].count,m)) return false;
        m.outB=m.firstRow=PX_MAX_U32;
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

bool testJointIslands()
{
    auto fail=[](int line) { std::fprintf(stderr,"Joint island lifecycle failed at line %d\n",line); return false; };
    PxsContactManager cm(0);
    auto& u=cm.getWorkUnit();
    u.mFlags=PxcNpWorkUnitFlag::eDYNAMIC_BODY0|PxcNpWorkUnitFlag::eDYNAMIC_BODY1;
    u.mNpIndex=0;
    u.mStatusFlags=PxcNpWorkUnitStatusFlag::eHAS_TOUCH;
    u.mRestDistance=u.mTorsionalPatchRadius=u.mMinTorsionalPatchRadius=0;
    PxsContactManager* slots[]={&cm};
    PxsContactManagerOutput out={};
    out.nbPatches=1;
    const vk::PartitionBucket bucket={slots,&out,1};
    Dy::Constraint joints[4]={};
    for(unsigned i=0;i<4;i++) joints[i].index=100+i;
    InlineIslands dispatcher;
    IG::SimpleIslandManager graph(true,true,0);
    vk::RigidPartition partition(graph);
    vk::ContactEvents events;
    vk::TgsPartitionPlan plan;
    auto& data=*graph.getAccurateIslandSim().mGpuData;
    const auto a=graph.addNode(true,false,IG::Node::eRIGID_BODY_TYPE,nullptr);
    const auto b=graph.addNode(true,false,IG::Node::eRIGID_BODY_TYPE,nullptr);
    const auto contact=graph.addContactManager(&cm,a,b,nullptr,IG::Edge::eCONTACT_MANAGER);
    const auto pair=graph.addConstraint(&joints[0],a,b,nullptr);
    const auto anchor=graph.addConstraint(&joints[1],a,PxNodeIndex(),nullptr);
    const auto other=graph.addConstraint(&joints[2],a,PxNodeIndex(),nullptr);
    graph.firstPassIslandGen();
    graph.setEdgeConnected(contact,IG::Edge::eCONTACT_MANAGER);
    graph.secondPassIslandGen();
    auto update=[&]() { return partition.update(events,&bucket,1) && partition.plan(plan,8); };
    vk::TgsBodySlot bodies[3]={};
    auto check=[&]() {
        if(!update() || partition.size()!=4 || partition.staticCount()!=2 || plan.partitions()!=2 ||
           plan.count()!=2 || !partition.gather(bodies,3,1,2) || partition.interactions(a.index())!=4 ||
           partition.interactions(b.index())!=2) return false;
        auto* e=data.getFirstPartitionEdge(pair);
        auto* f=data.getFirstPartitionEdge(contact);
        vk::TgsManifold x={},y={};
        auto* mapping=partition.solverIndices();
        const auto n=partition.nodeCount();
        return e && f && !e->isContact() && f->isContact() &&
            !partition.route(*e,mapping,n,1,2,x) && !partition.routeJoint(*f,mapping,n,1,2,0,1,y) &&
            partition.routeJoint(*e,mapping,n,1,2,0,20,x) && partition.route(*f,mapping,n,1,2,y) &&
            x.partition==0 && y.partition==1 && x.bodyA==y.bodyA && x.bodyB==y.bodyB;
    };
    if(!check()) return fail(__LINE__);
    const auto* saved=data.getFirstPartitionEdge(pair);
    joints[0].index=PX_MAX_U32;
    if(partition.update(events,&bucket,1,&pair,1) || data.getFirstPartitionEdge(pair)!=saved ||
       partition.size()!=4 || partition.interactions(a.index())!=4) return fail(__LINE__);
    joints[0].index=100;
    graph.putNodeToSleep(a);
    graph.putNodeToSleep(b);
    if(!dispatcher.finish(graph) || !update() || partition.size() || partition.interactions(a.index()) ||
       data.getFirstPartitionEdge(pair)) return fail(__LINE__);
    graph.activateNode(a);
    graph.firstPassIslandGen();
    graph.secondPassIslandGen();
    if(!check()) return fail(__LINE__);
    graph.removeConnection(anchor);
    graph.firstPassIslandGen();
    graph.secondPassIslandGen();
    if(!update() || partition.size()!=3 || partition.staticCount()!=1) return fail(__LINE__);
    auto* e=data.getFirstPartitionEdge(other);
    vk::TgsManifold m={};
    if(!e || !partition.routeJoint(*e,partition.solverIndices(),partition.nodeCount(),1,2,2,1,m) ||
       m.entry!=0 || m.bodyB!=0 || m.partition!=PX_MAX_U32) return fail(__LINE__);
    graph.removeConnection(contact);
    if(!dispatcher.finish(graph)) return fail(__LINE__);
    const auto reused=graph.addConstraint(&joints[3],PxNodeIndex(),b,nullptr);
    graph.firstPassIslandGen();
    graph.secondPassIslandGen();
    if(reused!=contact || !update() || partition.size()!=3 || !partition.gather(bodies,3,1,2)) return fail(__LINE__);
    e=data.getFirstPartitionEdge(reused);
    if(!e || !partition.routeJoint(*e,partition.solverIndices(),partition.nodeCount(),1,2,3,2,m) ||
       m.partition!=1 || m.bodyA!=0 || m.bodyB!=partition.solverIndices()[b.index()]) return fail(__LINE__);
    std::printf("Joint island: shared partitions, sleep, wake, static removal and typed handle reuse checked\n");
    return true;
}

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
