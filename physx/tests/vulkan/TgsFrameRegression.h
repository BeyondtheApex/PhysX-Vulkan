// SPDX-License-Identifier: Apache-2.0
#pragma once

// Re-run the same CUDA trajectory with the active set and all manifold
// routes originating in SDK island generation. Keep the unsplit path too.
struct IslandPlatform
{
    std::vector<PxsContactManager> managers;
    std::vector<PxsContactManager*> slots;
    std::vector<PxsContactManagerOutput> outputs;
    std::vector<vk::TgsBodySlot> active;
    IG::SimpleIslandManager islands{true,true,0};
    vk::RigidPartition partition{islands};
    vk::ContactEvents events;
    vk::TgsPartitionPlan plan;

    bool update(const regression::FrameCase& c,const regression::primitive::Case& np,
                const vk::Buffer& packet,std::vector<char>& geometry)
    {
        const auto n=c.previousCount;
        if(c.step==1)
        {
            managers.reserve(n);
            outputs.resize(n);
            // Preserve the sparse stable node handles. Activate them in
            // scene order, independently of their numerical indices.
            std::vector<bool> kinematic(c.nodes.size());
            for(unsigned i=1;i<c.p.start;++i) kinematic[c.slots[i].node]=true;
            for(unsigned i=0;i<c.nodes.size();++i)
            {
                const auto node=islands.addNode(false,kinematic[i],IG::Node::eRIGID_BODY_TYPE,nullptr);
                if(node.index()!=i) return false;
            }
            for(unsigned i=1;i<c.slots.size();++i) islands.activateNode(PxNodeIndex(c.slots[i].node));
            const auto platform=c.mode==5 ? PxNodeIndex() : PxNodeIndex(c.slots[1].node);
            for(unsigned i=0;i<n;++i)
            {
                managers.emplace_back(i*2+13);
                slots.push_back(&managers.back());
                auto& u=slots.back()->getWorkUnit();
                u.mNpIndex=i<<7;
                u.mStatusFlags=0;
                u.mFlags=PxcNpWorkUnitFlag::eDYNAMIC_BODY0;
                if(c.mode!=5) u.mFlags|=PxcNpWorkUnitFlag::eHAS_KINEMATIC_ACTOR;
                u.mTorsionalPatchRadius=0.25f;
                u.mMinTorsionalPatchRadius=0.125f;
                islands.addContactManager(slots.back(),PxNodeIndex(np.instances[i].node),platform,nullptr,IG::Edge::eCONTACT_MANAGER);
            }
        }
        islands.firstPassIslandGen();
        const auto* header=static_cast<const vk::ContactChangeHeader*>(packet.mapped);
        const vk::ContactBucket bucket={header,vk::ContactChanges::activeOffset(n),slots.data(),n,outputs.data()};
        PxBitMap changed;
        if(!events.publish(&bucket,1,changed)) return false;
        for(auto* cm:slots) if(changed.boundedTest(cm->getIndex()))
        {
            const auto edge=cm->getWorkUnit().mEdgeIndex;
            if(cm->getTouchIdx()>0) islands.setEdgeConnected(edge,IG::Edge::eCONTACT_MANAGER);
            else islands.setEdgeDisconnected(edge);
        }
        islands.secondPassIslandGen();
        const vk::PartitionBucket bindings={slots.data(),outputs.data(),n};
        if(!partition.update(events,&bindings,1) || !partition.plan(plan,8) ||
           plan.count() || partition.staticCount()!=n) return false;
        const auto& graph=*islands.getAccurateIslandSim().mGpuData;
        active=c.slots;
        for(auto& slot:active) slot.node=slot.staticTouches=slot.interactions=PX_MAX_U32;
        if(!partition.gather(active.data(),unsigned(active.size()),c.p.start,c.p.bodies)) return false;
        for(unsigned i=0;i<active.size();++i)
        {
            if(active[i].node!=c.slots[i].node) return false;
            if(c.mode==5 && (active[i].interactions!=c.slots[i].interactions ||
               active[i].staticTouches!=c.slots[i].staticTouches)) return false;
        }
        std::vector<vk::TgsManifold> compact;
        for(unsigned j=0;j<n;++j)
        {
            const unsigned id=n-1-j;
            const auto* e=graph.getFirstPartitionEdge(slots[id]->getWorkUnit().mEdgeIndex);
            vk::TgsManifold m={};
            if(!e || e->mNextPatch || !partition.route(*e,partition.solverIndices(),partition.nodeCount(),c.p.start,c.p.bodies,m) ||
               partition.interactions(e->mNode0.index())!=1 || m.manager!=id) return false;
            m.firstRow=m.writeback=PX_MAX_U32;
            m.patchIndex=id+3;
            m.firstPrevious=id;
            m.previousCount=c.step>1 ? 1 : 0;
            compact.push_back(m);
        }
        geometry=c.packSource(&compact);
        return true;
    }
};

struct FrameDirectIO
{
    using C=regression::DirectCase;
    Inputs buffers,geometry;
    Bp::BroadPhase* bp=nullptr;
    static constexpr float radius=0.263f;
    vk::DirectRigid api;
    explicit FrameDirectIO(vk::Context& ctx) : buffers(ctx),geometry(ctx),api(ctx) {}
    ~FrameDirectIO() { if(bp) bp->release(); }

    bool begin(VkCommandBuffer cmd,const vk::Buffer& scene,const regression::FrameCase& c,unsigned fault)
    {
        const auto n=c.p.bodies,cap=unsigned(c.nodes.size());
        const auto input=std::make_unique<C>();
        if(!api.init() || !buffers.v.create(api.ctx,n*4,true) ||
           !buffers.r.create(api.ctx,sizeof(C::Data),true) ||
           !buffers.m.create(api.ctx,api.bytes(cap,true,true),true) ||
           !geometry.v.create(api.ctx,n*sizeof(vk::RigidShape),true) ||
           !geometry.r.create(api.ctx,n*2*sizeof(vk::RigidShapeResult),true)) return false;
        std::memset(geometry.r.mapped,0,size_t(geometry.r.size));
        auto* shapes=static_cast<vk::RigidShape*>(geometry.v.mapped);
        std::vector<PxBounds3> bounds(n);
        std::vector<Bp::FilterGroup::Enum> groups(n);
        std::vector<unsigned> handles(n);
        std::memcpy(buffers.r.mapped,&input->writes,sizeof(C::Data));
        std::memset(buffers.m.mapped,0,size_t(buffers.m.size));
        auto* ids=static_cast<unsigned*>(buffers.v.mapped);
        auto* flags=static_cast<unsigned*>(buffers.m.mapped)+api.flagsOffset(cap)/4;
        for(unsigned i=0;i<n;++i)
        {
            ids[i]=c.slots[i+c.p.start].node;
            flags[ids[i]]=api.live;
            shapes[i]={};
            shapes[i].node=ids[i];
            shapes[i].rotation={0,0,0,1};
            for(unsigned j=0;j<3;++j) { shapes[i].minimum[j]=-radius; shapes[i].maximum[j]=radius; }
            bounds[i]=PxBounds3::centerExtents(PxVec3(float(i),0,0),PxVec3(radius));
            handles[i]=i;
            groups[i]=Bp::FilterGroup::Enum(1+8*i);
        }
        if(fault==api.duplicate) ids[n-1]=ids[0];
        PxBroadPhaseDesc desc(PxBroadPhaseType::eGPU);
        desc.mFoundLostPairsCapacity=n*n;
        bp=vk::createBroadPhase(desc,api.ctx);
        if(!bp) return false;
        Bp::BpFilter filter(false,false);
        Bp::BroadPhaseUpdateData add(handles.data(),n,nullptr,0,nullptr,0,bounds.data(),groups.data(),nullptr,n,filter,false,false);
        bp->update(nullptr,add,nullptr);
        const vk::RigidShapeStream stream={geometry.v,geometry.r,n,0};
        return api.prepare(scene,buffers.v,buffers.r,buffers.m,cap,true,&stream) &&
               api.resetStatus(cmd) && (fault==32768 || transfer(cmd,n,true));
    }
    bool finish(VkCommandBuffer cmd,const regression::FrameCase& c)
    {
        return api.refreshIntegrated(cmd,c.p.start) &&
               vk::recordShapeBroadPhase(*bp,cmd,geometry.r,c.p.bodies,buffers.m) && transfer(cmd,c.p.bodies,false);
    }
    bool failed(unsigned error)
    {
        const auto input=std::make_unique<C>();
        unsigned found=0,lost=0;
        bp->getCreatedPairs(found); bp->getDeletedPairs(lost);
        const auto* cache=static_cast<const vk::RigidShapeResult*>(geometry.r.mapped);
        for(size_t i=0;i<geometry.v.size/sizeof(vk::RigidShape);++i)
            if(cache[i].updated || cache[i].pendingBroadPhase) return false;
        return !found && !lost && *static_cast<unsigned*>(buffers.m.mapped)==error &&
               !std::memcmp(buffers.r.mapped,&input->writes,sizeof(C::Data));
    }
    bool transfer(VkCommandBuffer cmd,unsigned n,bool write)
    {
        VkDeviceSize offset=0;
        for(unsigned field=0;field<5;++field)
        {
            if(write ? !api.write(cmd,PxRigidDynamicGPUAPIWriteType::Enum(field),n,0,offset) :
                       !api.read(cmd,PxRigidDynamicGPUAPIReadType::Enum(field),n,0,offset)) return false;
            offset+=C::count*(field ? 12 : 28);
        }
        return true;
    }
    bool check(const regression::FrameCase& c,const vk::TgsBodySim* sims,const vk::TgsNode* nodes)
    {
        if(*static_cast<unsigned*>(buffers.m.mapped)) return false;
        const auto& out=*static_cast<const C::Data*>(buffers.r.mapped);
        const auto* cache=static_cast<const vk::RigidShapeResult*>(geometry.r.mapped);
        const unsigned n=c.p.bodies;
        unsigned found=0,lost=0;
        const auto* pairs=bp->getCreatedPairs(found);
        bp->getDeletedPairs(lost);
        if(!found || lost) return false;
        std::vector<unsigned char> seen(n*n);
        for(unsigned i=0;i<found;++i)
        {
            const unsigned a=pairs[i].mVolA,b=pairs[i].mVolB;
            if(a>=b || b>=n || seen[a*n+b]++) return false;
        }
        // The COM frame is identity here. Check every packed getter against
        // the exact GPU results, then the full frame against CUDA below.
        for(unsigned i=0;i<c.p.bodies;++i)
        {
            const unsigned id=c.slots[i+c.p.start].node;
            const auto& s=sims[id];
            if(cache[i].updated!=1 || cache[i].pendingBroadPhase ||
               std::memcmp(&cache[i].rotation,&s.rotation,16) || std::memcmp(cache[i].position,&s.position,12)) return false;
            auto box=[&](unsigned index)
            {
                const auto& p=sims[c.slots[index+c.p.start].node].position;
                return PxBounds3::centerExtents(PxVec3(p.x,p.y,p.z),PxVec3(radius));
            };
            const PxBounds3 expected=box(i);
            if(std::memcmp(cache[i].minimum,&expected,24)) return false;
            for(unsigned j=i+1;j<n;++j)
                if(bool(seen[i*n+j])!=expected.intersects(box(j))) return false;
            if(std::memcmp(out.pose[i],&s.rotation,16) || std::memcmp(out.pose[i]+4,&s.position,12) ||
               std::memcmp(out.vectors[0][i],&s.linearMass,12) || std::memcmp(out.vectors[1][i],&s.angularClamp,12) ||
               std::memcmp(out.vectors[2][i],&nodes[id].linearAcceleration,12) ||
               std::memcmp(out.vectors[3][i],&nodes[id].angularAcceleration,12)) return false;
        }
        return true;
    }
};

struct FrameState
{
    DeviceBuffers retained;
    vk::PrimitiveNphase narrowphase;
    bool shortForces=false;
    std::unique_ptr<IslandPlatform> platform;
    explicit FrameState(vk::Context& ctx) : retained(ctx),narrowphase(ctx) {}
};

bool runFrame(vk::TgsBodies& pass,std::istream& ref,regression::FrameCase& c,ContactStats& stats,
              FrameState& state,DeviceBuffers& buf,const vk::AverageParams& layout,
              const vk::ContactStream* input,vk::PrepStream* source,std::vector<char>& geometry,
              const std::vector<char>& packed,const std::vector<char>& cache,size_t cacheBytes,unsigned expectedStatus)
{
    constexpr auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,copy=VK_PIPELINE_STAGE_TRANSFER_BIT;
    auto* d=buf.device;
    auto* h=buf.host;
    auto& storage=state.retained;
    auto& persistent=storage.device[8];
    auto& history=storage.device[7];
    auto cmd=pass.cmd;
    auto scene=c.scene();
    const bool fromGraph=state.platform && c.mode==5;
    if(fromGraph && c.step==1)
    {
        // Poison the source counts: a missed active-slot scatter must fail.
        const uint32_t dirty[2]={0xfefefefeu,0xcdcdcdcdu};
        for(unsigned i=c.p.start;i<c.slots.size();++i)
        {
            const auto offset=c.sims.size()*sizeof(c.sims[0])+c.slots[i].node*sizeof(c.nodes[0]);
            std::memcpy(scene.data()+offset+4,dirty,sizeof(dirty));
        }
    }
    if(!input) geometry=c.packSource();
    if(!pass.begin()) return false;
    if(c.step>1)
    {
        if(persistent.size!=scene.size() || !h[8].create(pass.ctx,scene.size(),true)) return false;
        std::swap(d[8],persistent);
        barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,compute|copy,
                VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    else if(!buf.upload(cmd,8,scene.data(),scene.size())) return false;
    if(c.historyStep>1) vkCmdFillBuffer(cmd,d[7].handle,cacheBytes,cache.size()-cacheBytes,0);
    auto* gpu=storage.device;
    vk::PrimitiveRange range={gpu[1],gpu[3],c.previousCount,0,c.previousCount,0,true,c.mode==3 ? 1u : 0u};
    regression::primitive::Case np;
    if(c.historyStep)
    {
        if(state.shortForces) range.forceBase=source->forceCount-c.previousCount+1;
        np.platform(c,true);
        const auto bytes=np.pack();
        if(!storage.upload(cmd,0,bytes.data(),bytes.size()) ||
           !storage.upload(cmd,1,c.step==1 ? np.results.data() : nullptr,np.results.size()*sizeof(np.results[0])) ||
           !storage.upload(cmd,2,nullptr,4) ||
           !storage.upload(cmd,3,nullptr,vk::ContactChanges::bytes(range.managers)) ||
           !storage.upload(cmd,4,nullptr,vk::ContactChanges::reportBytes(range.managers))) return false;
        vk::PrimitiveStream primitives={gpu[0],d[8],gpu[1],gpu[2],uint32_t(np.pairs.size()),uint32_t(np.shapes.size()),
            uint32_t(np.materials.size()),uint32_t(np.instances.size()),uint32_t(c.nodes.size()),&gpu[3],&gpu[4]};
        if(!state.narrowphase.record(cmd,primitives)) return false;
        source->primitives=&range;
        if(state.platform)
        {
            // Only the event prefix is needed for the SDK's CPU tasks.
            // Geometry, transforms and the friction cache stay on the GPU.
            barrier(cmd,compute,VK_ACCESS_SHADER_WRITE_BIT,copy,VK_ACCESS_TRANSFER_READ_BIT);
            const VkBufferCopy prefix={0,0,vk::ContactChanges::activeOffset(range.managers)};
            vkCmdCopyBuffer(cmd,gpu[3].handle,storage.host[3].handle,1,&prefix);
            barrier(cmd,copy,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
            if(!pass.finish() || !state.platform->update(c,np,storage.host[3],geometry) || !pass.begin()) return false;
            source->plan=&state.platform->plan;
            barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,compute|copy,
                    VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT);
            if(fromGraph)
            {
                const auto slotBytes=c.slots.size()*sizeof(c.slots[0]);
                vkCmdUpdateBuffer(cmd,d[8].handle,scene.size()-slotBytes,slotBytes,state.platform->active.data());
            }
        }
    }
    std::unique_ptr<FrameDirectIO> direct;
    if(c.direct)
    {
        direct=std::make_unique<FrameDirectIO>(pass.ctx);
        if(!direct->begin(cmd,d[8],c,expectedStatus)) return false;
    }
    const vk::FrameStream frame={d[8],d[6],uint32_t(c.nodes.size()),1.f/c.invDt,c.substepForces,c.stabilize,fromGraph,
                                 c.direct,false,false,direct ? &direct->buffers.m : nullptr};
    if(!buf.upload(cmd,0,c.velocities.data(),c.velocities.size()*16) ||
       !buf.upload(cmd,1,input ? nullptr : c.refs.data(),c.refs.size()*4) ||
       !buf.upload(cmd,2,c.active.data(),c.active.size()*4) ||
       !buf.upload(cmd,3,nullptr,c.bodies.size()*sizeof(c.bodies[0])) ||
       !buf.upload(cmd,4,nullptr,pass.statusBytes(layout,input,source)) ||
       !buf.upload(cmd,6,geometry.data(),geometry.size()) ||
       (input && (!buf.upload(cmd,5,packed.data(),packed.size()) ||
                  (c.historyStep<=1 && !buf.upload(cmd,7,cache.data(),cache.size())))) ||
       !pass.initialize(layout,d[0],d[1],d[2],d[3],d[4],c.accelerationStep,c.invDt,input,source,&frame) ||
       !pass.solveContactIsland(c.positions,c.velocitiesCount,c.substepForces)) return false;
    if(direct && !direct->finish(cmd,c)) return false;
    barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,copy,VK_ACCESS_TRANSFER_READ_BIT);
    for(unsigned i:{3u,4u,6u,8u}) buf.download(cmd,i,i);
    if(input) buf.download(cmd,7,7);
    if(c.historyStep) for(unsigned i:{1u,3u,4u}) storage.download(cmd,i,i);
    barrier(cmd,copy,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
    if(!pass.finish()) return false;
    if(direct) direct->bp->fetchBroadPhaseResults();
    if(c.step) std::swap(d[8],persistent);
    if(c.historyStep) std::swap(d[7],history);
    const auto status=*static_cast<const uint32_t*>(h[4].mapped);
    if(expectedStatus)
    {
        if(direct && !direct->failed(expectedStatus)) return false;
        if(status!=expectedStatus) std::fprintf(stderr,"TGS validation status %u\n",status);
        const size_t first=expectedStatus==65536 ? c.frames.size()*sizeof(c.frames[0]) : 0;
        return status==expectedStatus && checkBytes(h[8].mapped,scene.data(),c.sims.size()*sizeof(c.sims[0]),"saved bodies") &&
               checkBytes(static_cast<const char*>(h[6].mapped)+first,geometry.data()+first,geometry.size()-first,"saved geometry") &&
               (!input || checkBytes(h[7].mapped,cache.data(),cache.size(),"saved cache"));
    }
    if(status)
    {
        std::fprintf(stderr,"TGS frame status %u\n",status);
        return false;
    }
    auto read=[&](auto& values) {
        return bool(ref.read(reinterpret_cast<char*>(values.data()),values.size()*sizeof(values[0])));
    };
    if(c.historyStep)
    {
        if(!read(np.results)) return false;
        if(!checkBytes(storage.host[1].mapped,np.results.data(),np.results.size()*sizeof(np.results[0]),"resident NP"))
            return false;
        const size_t base=c.frames.size()*sizeof(c.frames[0]);
        const size_t points=base+c.manifolds.size()*sizeof(c.manifolds[0]);
        for(uint32_t i=0;i<c.previousCount;++i)
        {
            vk::TgsManifold m;
            auto* entry=geometry.data()+base+i*sizeof(m);
            std::memcpy(&m,entry,sizeof(m));
            const auto& patch=np.results[m.manager];
            m.firstPoint=i*2;
            m.count=patch.count;
            m.writeback=range.forceBase+m.manager*patch.count;
            m.normalRestitution=patch.normalRestitution;
            m.material={0,patch.staticFriction,patch.dynamicFriction,patch.damping};
            std::memcpy(entry,&m,sizeof(m));
            for(unsigned j=0;j<patch.count;++j)
            {
                const vk::TgsPoint point={patch.points[j],{0,0,0,PX_MAX_F32}};
                std::memcpy(geometry.data()+points+(i*2+j)*sizeof(point),&point,sizeof(point));
            }
        }
    }
    if(!read(c.sims) || !read(c.nodes) || !read(c.slots) || !read(c.frames)) return false;
    const auto* sims=static_cast<const vk::TgsBodySim*>(h[8].mapped);
    const auto* nodes=reinterpret_cast<const vk::TgsNode*>(sims+c.sims.size());
    if(direct && !direct->check(c,sims,nodes)) return false;
    const auto* slots=reinterpret_cast<const vk::TgsBodySlot*>(nodes+c.nodes.size());
    const auto* frames=static_cast<const vk::TgsPrepBody*>(h[6].mapped);
    const auto* bodies=static_cast<const vk::TgsBodyData*>(h[3].mapped);
    auto scalar=[&](float a,float& b,const char* label,size_t i) { stats.sample(a,b,label,i); b=a; };
    for(size_t i=0;i<c.slots.size();++i)
    {
        vk::TgsVector v[2];
        if(!ref.read(reinterpret_cast<char*>(v),sizeof(v))) return false;
        stats.vector(bodies[i].linear,v[0],"initial linear",i);
        stats.vector(bodies[i].angular,v[1],"initial angular",i);
        if(!checkBytes(&bodies[i].linear,v,sizeof(v),"solver initial")) return false;
        if(i<c.p.start) continue;
        auto& slot=c.slots[i];
        const auto j=slot.node;
        if(j>=c.sims.size() || j!=slots[i].node) return false;
        auto& s=c.sims[j];
        auto& f=c.frames[i];
        scalar(slots[i].wakeCounter,slot.wakeCounter,"slot wake",i);
        scalar(sims[j].thresholds.y,s.thresholds.y,"wake",i);
        scalar(sims[j].sleepAngularScale.w,s.sleepAngularScale.w,"scale",i);
        scalar(sims[j].sleepLinearFreeze.w,s.sleepLinearFreeze.w,"freeze",i);
        stats.vector(sims[j].linearMass,s.linearMass,"linear",i);
        stats.vector(sims[j].angularClamp,s.angularClamp,"angular",i);
        stats.vector(sims[j].sleepAngularScale,s.sleepAngularScale,"sleep angular",i);
        stats.vector(sims[j].sleepLinearFreeze,s.sleepLinearFreeze,"sleep linear",i);
        stats.vector(sims[j].position,s.position,"position",i);
        stats.vector(sims[j].rotation,s.rotation,"rotation",i);
        scalar(sims[j].rotation.w,s.rotation.w,"rotation w",i);
        stats.vector(nodes[j].previousLinear,c.nodes[j].previousLinear,"previous linear",i);
        stats.vector(nodes[j].previousAngular,c.nodes[j].previousAngular,"previous angular",i);
        stats.vector(frames[i].linearMass,f.linearMass,"world linear",i);
        stats.vector(frames[i].angularClamp,f.angularClamp,"world angular",i);
        stats.vector(frames[i].position,f.position,"previous position",i);
        stats.vector(frames[i].rotation,f.rotation,"previous rotation",i);
        scalar(frames[i].rotation.w,f.rotation.w,"previous rotation w",i);
        stats.vector(frames[i].inertia0,f.inertia0,"inertia x",i);
        stats.vector(frames[i].inertia1,f.inertia1,"inertia y",i);
        stats.vector(frames[i].inertia2,f.inertia2,"inertia z",i);
    }
    std::memcpy(geometry.data(),c.frames.data(),c.frames.size()*sizeof(*frames));
    if(!checkBytes(h[8].mapped,c.scene().data(),scene.size(),"scene") ||
       !checkBytes(h[6].mapped,geometry.data(),geometry.size(),"frames")) return false;
    if(input)
    {
        if(c.historyStep)
        {
            if(!read(c.cache)) return false;
            const auto* actual=static_cast<const vk::TgsFrictionCache*>(h[7].mapped);
            const size_t bytes=c.previousCount*sizeof(*actual);
            if(!checkBytes(actual+source->previousBase,c.cache.data(),bytes,"previous platform cache") ||
               !checkBytes(actual+source->currentBase,c.cache.data()+c.previousCount,bytes,"platform cache")) return false;
        }
        if(!read(c.report)) return false;
        auto* report=reinterpret_cast<float*>(static_cast<char*>(h[7].mapped)+cacheBytes);
        if(c.historyStep)
        {
            const auto& header=*static_cast<const vk::ContactChangeHeader*>(storage.host[3].mapped);
            std::vector<PxsContactManagerOutput> outputs(range.managers);
            auto bind=[&](unsigned capacity) {
                return vk::ContactEvents::bindReports(header,storage.host[3].size,static_cast<PxU8*>(storage.host[4].mapped),
                    storage.host[4].size,report+range.forceBase,capacity,outputs.data(),range.managers);
            };
            for(auto& out:outputs) out.nbContacts=0xffff;
            if(!header.points || bind(header.points-1)) return false;
            for(auto& out:outputs) if(out.nbContacts!=0xffff) return false;
            if(!bind(source->forceCount-range.forceBase)) return false;
            unsigned force=range.forceBase;
            for(const auto& out:outputs)
            {
                if(!out.contactForces || out.contactForces!=report+force || out.nbPatches!=1) return false;
                for(unsigned j=0;j<out.nbContacts;++j)
                    if(std::abs(out.contactForces[j]-c.report[force++])>8*std::numeric_limits<float>::epsilon()) return false;
            }
            if(force!=range.forceBase+header.points) return false;
        }
        for(size_t i=0;i<c.report.size();++i)
            if(i>=source->forceCount && (i-source->forceCount)%13==12)
            {
                if(std::memcmp(report+i,&c.report[i],4)) return false;
            }
            else stats.sample(report[i],c.report[i],"frame report",i);
    }
    return stats.valid;
}
