// SPDX-License-Identifier: Apache-2.0
#pragma once

static bool testScenePoses(vk::Context& ctx,vk::SceneShapeCache& cache,vk::DirectRigid& upload)
{
    Inputs data(ctx);
    vk::ScenePoses poses(ctx);
    if(!data.v.create(ctx,128,true) || !data.r.create(ctx,128,false) || !data.m.create(ctx,128,true)) return false;
    const PxTransform identity(PxIdentity),rotated(PxQuat(0,1,0,0));
    const PxTransform fixedPose(PxVec3(-2,3,4));
    for(unsigned f=0;f<3;++f)
    {
        poses.begin();
        // Pose 3 rotates in place on step 1, retaining the same bounds.
        // Both dynamic IDs are repeated to model shared contact managers.
        for(unsigned i=0;i<1024;++i)
        {
            if(!poses.collect(cache,3,f==1 ? rotated : identity,0.125f) ||
               !poses.collect(cache,4097,fixedPose,0.25f) ||
               !poses.collect(cache,1,identity,0.5f)) return false;
        }
        const unsigned resident=f==1 ? 1u : 2u;
        if(poses.count()!=3 || poses.residentCount()!=resident || poses.bytes()!=96 ||
           poses.uploadBytes()!=96-24*resident || !upload.begin() ||
           !poses.record(upload.cmd,cache,data.v,data.r)) return false;
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(upload.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        const VkBufferCopy copy={0,0,poses.bytes()};
        vkCmdCopyBuffer(upload.cmd,data.r.handle,data.m.handle,1,&copy);
        barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(upload.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
            0,1,&barrier,0,nullptr,0,nullptr);
        if(!upload.finish()) return false;
        const auto* result=static_cast<const vk::PrimitiveTransform*>(data.m.mapped);
        auto check=[&](unsigned id,vk::PrimitiveTransform expected) {
            const auto slot=poses.transform(id);
            return slot<poses.count() && !std::memcmp(&result[slot],&expected,sizeof(expected));
        };
        if(!check(1,{{0,0,0,1},{17,0,0,0.5f}}) || !check(4097,{{0,0,0,1},{-2,3,4,0.25f}})) return false;
        if(f==1 ? !check(3,{{0,1,0,0},{0,0,0,0.125f}}) : !check(3,{{0,0,0,1},{16,0,0,0.125f}})) return false;
    }
    std::puts("Scene poses: 3072 references, three transforms, device gather and orientation edits passed");
    return true;
}

// Deliberately separate the device results from the SDK snapshot. Only
// the GPU packet can produce the first overlap. A host edit must override
// it on the next update even while a second leaf still uses the cache.
static bool testMixedShapeBounds(vk::Context& ctx)
{
    PxSceneDesc desc{PxTolerancesScale()};
    desc.gpuDynamicsConfig.foundLostPairsCapacity=32;
    auto release=[](Bp::BroadPhase* p){ p->release(); };
    std::unique_ptr<Bp::BroadPhase,decltype(release)> bp(vk::createSceneBroadPhase(desc,ctx),release);
    if(!bp) return false;
    auto& cache=vk::shapeCache(*bp);
    auto box=[](float x){ return PxBounds3::centerExtents(PxVec3(x,0,0),PxVec3(0.25f)); };
    PxBounds3 bounds[]={box(0),box(10),box(20),box(30)};
    unsigned ids[]={0,1,2,3},env[]={1,1,1,1};
    float distances[]={0,0,0,0};
    Bp::FilterGroup::Enum groups[4];
    for(unsigned i=0;i<4;++i) groups[i]=Bp::FilterGroup::Enum(1+i*8);
    Bp::BpFilter filter(false,false);
    Bp::BroadPhaseUpdateData add(ids,4,nullptr,0,nullptr,0,bounds,groups,distances,env,4,filter,false,false);
    bp->update(nullptr,add,nullptr);
    vk::RigidShapeResult device[2]={};
    if(vk::hasBroadPhaseError(*bp) || !cache.host.create(ctx,sizeof(device),true) ||
       !cache.gpu.create(ctx,sizeof(device),false) || !cache.indices.resize(4,~0u)) return false;
    auto* snapshot=static_cast<vk::RigidShapeResult*>(cache.host.mapped);
    for(unsigned i=0;i<2;++i)
    {
        unsigned id=3-i*2;
        cache.active.pushBack(id);
        cache.indices[id]=i;
        snapshot[i]={};
        snapshot[i].rotation.w=device[i].rotation.w=1;
        device[i].position[0]=float(i+16);
        std::memcpy(snapshot[i].minimum,&bounds[id],sizeof(PxBounds3));
        PxBounds3 b=box(i ? 0.625f : 20.f);
        std::memcpy(device[i].minimum,&b,sizeof(b));
    }
    vk::DirectRigid upload(ctx);
    if(!upload.init() || !upload.begin()) return false;
    vkCmdUpdateBuffer(upload.cmd,cache.gpu.handle,0,sizeof(device),device);
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(upload.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,1,&barrier,0,nullptr,0,nullptr);
    if(!upload.finish()) return false;
    cache.published=true;
    if(!testScenePoses(ctx,cache,upload)) return false;
    Bp::BroadPhaseUpdateData update(nullptr,0,ids,4,nullptr,0,bounds,groups,distances,env,4,filter,false,false);
    auto check=[&](int created,int deleted) {
        bp->update(nullptr,update,nullptr);
        unsigned count=0;
        auto match=[](const Bp::BroadPhasePair* pairs,unsigned n,int expected) {
            return expected<0 ? n==0 : n==1 && pairs[0].mVolA==unsigned(expected) && pairs[0].mVolB==unsigned(expected+1);
        };
        const auto* found=bp->getCreatedPairs(count);
        if(vk::hasBroadPhaseError(*bp) || !match(found,count,created)) return false;
        const auto* lost=bp->getDeletedPairs(count);
        return match(lost,count,deleted);
    };
    distances[1]=0.25f;
    env[3]=2;
    if(!check(0,-1)) return false;
    bounds[1]=box(12.f);
    env[3]=1;
    if(!check(2,0)) return false;
    cache.invalidate(3);
    if(!check(-1,2)) return false;
    std::puts("Mixed scene bounds: resident geometry, distance, environment, host edit and invalidation passed");
    return true;
}
struct ShapeFixture
{
    using C=regression::ShapeCase;
    using B=regression::DirectCase;
    using D=vk::DirectRigid;
    vk::Context& ctx;
    Inputs body,storage;
    D pass;
    unsigned capacity=0,count=0;
    C::Shape* shapes=nullptr;
    C::Result* cache=nullptr;
    B::Body* sims=nullptr;
    vk::TgsNode* nodes=nullptr;
    unsigned* ids=nullptr;
    unsigned* status=nullptr;
    float* poses=nullptr;
    explicit ShapeFixture(vk::Context& context) : ctx(context),body(ctx),storage(ctx),pass(ctx) {}

    bool init(unsigned n,unsigned slots,unsigned vertices)
    {
        capacity=n;
        count=slots;
        if(!pass.init() || !body.v.create(ctx,n*(sizeof(B::Body)+sizeof(vk::TgsNode)),true) ||
           !body.r.create(ctx,n*4,true) || !body.m.create(ctx,n*28,true) ||
           !storage.v.create(ctx,D::bytes(n,false,true),true) ||
           !storage.r.create(ctx,slots*sizeof(C::Shape)+vertices*sizeof(C::V),true) ||
           !storage.m.create(ctx,2*slots*sizeof(C::Result),true)) return false;
        shapes=static_cast<C::Shape*>(storage.r.mapped);
        cache=static_cast<C::Result*>(storage.m.mapped);
        sims=static_cast<B::Body*>(body.v.mapped);
        nodes=reinterpret_cast<vk::TgsNode*>(sims+n);
        ids=static_cast<unsigned*>(body.r.mapped);
        poses=static_cast<float*>(body.m.mapped);
        status=static_cast<unsigned*>(storage.v.mapped);
        std::memset(status,0,size_t(storage.v.size));
        std::memset(cache,0xcd,size_t(storage.m.size));
        std::memset(sims,0,size_t(body.v.size));
        for(unsigned i=0;i<slots;++i) cache[i].updated=cache[i].pendingBroadPhase=0;
        for(unsigned i=0;i<n;++i)
        {
            ids[i]=i;
            status[D::flagsOffset(n)/4+i]=D::live;
        }
        const vk::RigidShapeStream stream={storage.r,storage.m,slots,vertices};
        return pass.prepare(body.v,body.r,body.m,storage.v,n,false,&stream);
    }
    bool begin(unsigned n)
    {
        return pass.begin() && pass.resetStatus(pass.cmd) &&
               pass.write(pass.cmd,PxRigidDynamicGPUAPIWriteType::eGLOBAL_POSE,n,0,0);
    }
};

static bool testShapeBroadPhase(vk::Context& ctx)
{
    // One unchanged leaf and two moving shapes per cluster. Some pairs
    // only overlap after applying the contact distance, others are filtered.
    constexpr unsigned clusters=90,n=3*clusters;
    ShapeFixture f(ctx);
    if(!f.init(n,n+1,0)) return false;
    PxBroadPhaseDesc desc(PxBroadPhaseType::eGPU);
    desc.mFoundLostPairsCapacity=n;
    auto release=[](Bp::BroadPhase* p){ p->release(); };
    std::unique_ptr<Bp::BroadPhase,decltype(release)> bp(vk::createBroadPhase(desc,ctx),release);
    if(!bp) return false;
    Bp::BpFilter filter(false,false);
    PxBounds3 bounds[n];
    Bp::FilterGroup::Enum groups[n];
    float distances[n];
    unsigned env[n],handles[n];
    for(unsigned i=0;i<n;++i)
    {
        handles[i]=i;
        const unsigned g=i/3;
        groups[i]=Bp::FilterGroup::Enum(1+8*(i%3==1 && g%5==0 ? i-1 : i));
        distances[i]=0.09375f;
        env[i]=i%3==1 && g%7==0 ? 2 : 1;
        bounds[i]=PxBounds3::centerExtents(PxVec3(4.f*i,0,0),PxVec3(0.25f));
        f.sims[i].actorRotation={0,0,0,1};
        f.nodes[i].solverIndex=~0u;
        auto& s=f.shapes[i];
        s={};
        s.node=i;
        s.rotation={0,0,0,1};
        for(unsigned j=0;j<3;++j) { s.minimum[j]=-0.25f; s.maximum[j]=0.25f; }
    }
    // Extra shape updates the transform cache but has no registered BP leaf.
    f.shapes[n]=f.shapes[1];
    Bp::BroadPhaseUpdateData add(handles,n,nullptr,0,nullptr,0,bounds,groups,distances,env,n,filter,false,false);
    bp->update(nullptr,add,nullptr);
    unsigned found=0,lost=0;
    bp->getCreatedPairs(found);
    if(found || vk::hasBroadPhaseError(*bp)) return false;

    auto run=[&](unsigned which,bool viaIntegration=false)
    {
        for(unsigned j=0;j<clusters;++j)
        {
            const unsigned i=3*j+1;
            // Each normal update places leaf 1 near the left or right
            // neighbour. In the overflow case all moving leaves coincide.
            float x=which==2 ? 0.f : which==1 ? 4.f*(i+1)-0.625f : 4.f*(i-1)+0.625f;
            f.ids[j]=i;
            float pose[]={0,0,0,1,x,0,0};
            std::memcpy(f.poses+j*7,pose,sizeof(pose));
            if(viaIntegration)
            {
                f.nodes[i].solverIndex=j+1;
                f.sims[i].rotation={0,0,0,1};
                f.sims[i].position={x,0,0,0};
            }
        }
        auto& pass=f.pass;
        if(viaIntegration)
        {
            if(!pass.begin() || !pass.resetStatus(pass.cmd) || !pass.refreshIntegrated(pass.cmd,1)) return false;
        }
        else if(!f.begin(clusters)) return false;
        if(!vk::recordShapeBroadPhase(*bp,pass.cmd,f.storage.m,n+1,f.storage.v) ||
           vk::recordShapeBroadPhase(*bp,pass.cmd,f.storage.m,n+1,f.storage.v) || !pass.finish()) return false;
        bp->fetchBroadPhaseResults();
        const auto* added=bp->getCreatedPairs(found);
        const auto* removed=bp->getDeletedPairs(lost);
        if(which==2)
        {
            if(found || lost || *f.status!=vk::DirectRigid::pairOverflow) return false;
            for(unsigned j=0;j<clusters;++j) if(!f.cache[3*j+1].pendingBroadPhase) return false;
            return true;
        }
        if(*f.status || f.cache[n].updated!=1) return false;
        for(unsigned i=0;i<=n;++i) if(f.cache[i].pendingBroadPhase) return false;
        auto check=[&](const Bp::BroadPhasePair* pairs,unsigned count,unsigned side)
        {
            std::vector<unsigned char> seen(clusters);
            for(unsigned i=0;i<count;++i)
            {
                const unsigned a=pairs[i].mVolA,b=pairs[i].mVolB;
                if(a>=n || a%3!=side || b!=a+1 || seen[a/3]) return false;
                seen[a/3]=true;
            }
            for(unsigned j=0;j<clusters;++j)
                if(seen[j]!=(j%7!=0 && (side==1 || j%5!=0))) return false;
            return true;
        };
        return check(added,found,which) && (which==0 && !viaIntegration ? lost==0 : check(removed,lost,1-which));
    };
    if(!run(0)) return false;
    // One corrupt cache slot must prevent an otherwise valid separation
    // earlier in the same batch from committing.
    f.cache[4].minimum[0]=1000;
    f.cache[4].maximum[0]=1001;
    f.cache[4].pendingBroadPhase=1;
    f.cache[n-2].maximum[1]=std::numeric_limits<float>::quiet_NaN();
    f.cache[n-2].pendingBroadPhase=1;
    if(!f.pass.begin() || !f.pass.resetStatus(f.pass.cmd) ||
       !vk::recordShapeBroadPhase(*bp,f.pass.cmd,f.storage.m,n+1,f.storage.v) || !f.pass.finish()) return false;
    bp->fetchBroadPhaseResults();
    bp->getCreatedPairs(found);
    bp->getDeletedPairs(lost);
    if(*f.status!=vk::DirectRigid::invalidShape || found || lost ||
       !f.cache[4].pendingBroadPhase || !f.cache[n-2].pendingBroadPhase) return false;
    if(!run(2) || !run(1) || !run(0,true)) return false;
    // The regular host delta stream must still work after direct recording.
    Bp::BroadPhaseUpdateData reset(nullptr,0,handles,n,nullptr,0,bounds,groups,distances,env,n,filter,false,false);
    bp->update(nullptr,reset,nullptr);
    unsigned last=0;
    bp->getDeletedPairs(last);
    std::printf("Shape cache -> broadphase: %u registered leaves, %u restored pairs, overflow rollback and retry\n",n,last);
    return last==found && last!=0 && !vk::hasBroadPhaseError(*bp);
}

static bool testRigidShapes(vk::Context& ctx,std::istream& ref)
{
    using C=regression::ShapeCase;
    using B=regression::DirectCase;
    std::vector<C::Result> oracle(C::count);
    if(!ref.read(reinterpret_cast<char*>(oracle.data()),C::count*sizeof(C::Result))) return false;
    ShapeFixture f(ctx);
    const auto b=std::make_unique<B>();
    const auto c=std::make_unique<C>();
    if(!f.init(B::capacity,C::count,C::vertices)) return false;
    std::memcpy(f.sims,b->bodies,sizeof(b->bodies));
    std::memcpy(f.ids,b->ids,sizeof(b->ids));
    std::memcpy(f.poses,b->writes.pose,sizeof(b->writes.pose));
    std::memcpy(f.shapes,c->shapes,sizeof(c->shapes));
    std::memcpy(f.shapes+C::count,c->points,sizeof(c->points));
    if(!f.begin(B::count) || !f.pass.finish() || *f.status) return false;
    unsigned changed=0,tight=0,bad=0,probe=0;
    float poseError=0,boundsError=0;
    bool moved[B::capacity]={};
    for(unsigned i=0;i<B::count;++i) moved[b->ids[i]]=true;
    for(unsigned i=0;i<C::count;++i)
    {
        const auto& s=f.shapes[i];
        const auto& got=f.cache[i];
        const auto& want=oracle[i];
        const bool active=s.node!=~0u && moved[s.node];
        if(want.updated!=unsigned(active) || got.updated!=want.updated || got.pendingBroadPhase!=want.updated ||
           got.flags!=want.flags || (!active && std::memcmp(&got,&want,sizeof(got))))
        {
            std::fprintf(stderr,"Shape %u owner %u dirty %u/%u\n",i,s.node,got.updated,want.updated);
            return false;
        }
        if(!active) continue;
        ++changed;
        if(s.vertices) { ++tight; probe=i; }
        for(unsigned j=0;j<14;++j)
        {
            if(j==7) continue;
            float x,y;
            std::memcpy(&x,reinterpret_cast<const char*>(&got)+4*j,4);
            std::memcpy(&y,reinterpret_cast<const char*>(&want)+4*j,4);
            float& maximum=j<7 ? poseError : boundsError;
            const float diff=std::abs(x-y);
            maximum=std::max(maximum,diff);
            if(!(diff<=8*std::numeric_limits<float>::epsilon()) && bad++<6)
                std::fprintf(stderr,"Shape %u type %u word %u CUDA %.9g Vulkan %.9g\n",i,s.type,j,y,x);
        }
    }
    std::printf("Rigid shapes: %u slots, %u updated, %u tight hulls, max pose %.9g bounds %.9g, %u errors\n",
                C::count,changed,tight,poseError,boundsError,bad);
    if(bad || !changed || !tight) return false;
    // A single invalid vertex range must cancel *both* scene and shape
    // publication, including otherwise valid nodes in other workgroups.
    std::vector<B::Body> before(f.sims,f.sims+B::capacity);
    std::vector<C::Result> saved(f.cache,f.cache+C::count);
    f.poses[4]+=2;
    f.shapes[probe].first=UINT32_MAX;
    if(!f.begin(B::count) || !f.pass.finish() || *f.status!=vk::DirectRigid::invalidShape ||
       std::memcmp(before.data(),f.sims,sizeof(b->bodies)) ||
       std::memcmp(saved.data(),f.cache,C::count*sizeof(C::Result))) return false;
    f.shapes[probe]=c->shapes[probe];
    if(!f.begin(B::count) || !f.pass.finish() || *f.status ||
       !std::memcmp(before.data(),f.sims,sizeof(b->bodies)) ||
       !std::memcmp(saved.data(),f.cache,C::count*sizeof(C::Result))) return false;
    return testShapeBroadPhase(ctx) && testMixedShapeBounds(ctx);
}
