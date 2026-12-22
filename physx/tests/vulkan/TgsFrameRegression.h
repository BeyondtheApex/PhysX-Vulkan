// SPDX-License-Identifier: Apache-2.0
#pragma once

struct FrameState
{
    DeviceBuffers retained;
    vk::PrimitiveNphase narrowphase;
    bool shortForces=false;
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
    }
    const vk::FrameStream frame={d[8],d[6],uint32_t(c.nodes.size()),1.f/c.invDt,c.substepForces,c.stabilize};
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
    barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,copy,VK_ACCESS_TRANSFER_READ_BIT);
    for(unsigned i:{3u,4u,6u,8u}) buf.download(cmd,i,i);
    if(input) buf.download(cmd,7,7);
    if(c.historyStep) for(unsigned i:{1u,3u,4u}) storage.download(cmd,i,i);
    barrier(cmd,copy,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
    if(!pass.finish()) return false;
    if(c.step) std::swap(d[8],persistent);
    if(c.historyStep) std::swap(d[7],history);
    const auto status=*static_cast<const uint32_t*>(h[4].mapped);
    if(expectedStatus)
    {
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
