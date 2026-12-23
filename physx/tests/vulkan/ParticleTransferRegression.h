// SPDX-License-Identifier: Apache-2.0
struct ParticleUsers
{
    vk::Context& ctx;
    vk::ParticleTransfer transfer;
    vk::ParticleSlice slices[Transfers::num]={};

    explicit ParticleUsers(vk::Context& context):ctx(context),transfer(context) {}
    ~ParticleUsers()
    {
        for(auto& s:slices)
            for(auto* b:{&s.positions,&s.velocities,&s.phases,&s.rest}) b->destroy(ctx.device);
    }
    bool init(U i,U n,U active,U flags,const void* pos,const void* vel,const void* phase,const void* rest)
    {
        auto upload=[&](vk::Buffer& b,const void* src,U bytes) {
            if(!b.create(ctx,bytes,true,false,true)) return false;
            std::memcpy(b.mapped,src,bytes);
            return true;
        };
        auto& s=slices[i];
        s.id=1009-17*i;
        s.capacity=n;
        s.count=active;
        s.flags=flags;
        return upload(s.positions,pos,16*n) && upload(s.velocities,vel,16*n) &&
               upload(s.phases,phase,4*n) && (!rest || upload(s.rest,rest,16*n));
    }
    bool setup(const Case& c)
    {
        const U cuts[]={0,1,1,c.live/2,c.live};
        for(U i=0;i<4;++i)
        {
            const U at=cuts[i],m=cuts[i+1]-at;
            if(!init(i,m?m:1,m,0,c.state.data()+at,c.state.data()+c.n+at,c.meta.data()+1+at,
                     c.hasRest()?c.meta.data()+c.restBase()+4*at:nullptr)) return false;
        }
        return true;
    }
    bool frame(VkCommandBuffer cmd,const Case& c,const vk::ParticleGrid& grid,vk::Buffer* gpu)
    {
        return setup(c) && transfer.gather(cmd,grid,gpu[0],gpu[1],gpu[5],slices,4);
    }
    bool published(const Case& c,const vk::ParticleTransfer* layout=nullptr) const
    {
        if(!layout) layout=&transfer;
        for(U i=0;i<4;++i)
        {
            const auto& s=slices[i];
            const U at=layout->offset(i);
            if(std::memcmp(s.positions.mapped,c.state.data()+at,16*s.count) ||
               std::memcmp(s.velocities.mapped,c.state.data()+c.n+at,16*s.count) ||
               std::memcmp(s.phases.mapped,c.meta.data()+1+at,4*s.count) ||
               (s.rest.handle && std::memcmp(s.rest.mapped,c.meta.data()+c.restBase()+4*at,16*s.count))) return false;
        }
        return layout->count()==c.live;
    }
};

struct TransferChecks : ParticleUsers
{
    vk::Buffer arrays[5];
    explicit TransferChecks(vk::Context& context):ParticleUsers(context) {}
    ~TransferChecks() { for(auto& b:arrays) b.destroy(ctx.device); }
    bool run(vk::ComputePass& pass,std::istream& input)
    {
        Transfers t,expected;
        for(auto* v:{&expected.state,&expected.meta,&expected.user})
            if(!input.read(reinterpret_cast<char*>(v->data()),4*v->size())) return false;
        for(U i=0;i<t.num;++i)
        {
            const U* src=t.user.data()+t.start[i];
            const U n=t.maxCount(i);
            if(!init(i,n,t.counts[i],t.masks[i],src,src+4*n,src+8*n,t.rest(i)?src+t.restStart(i):nullptr)) return false;
        }
        for(U i=0;i<5;++i)
            if(!arrays[i].create(ctx,i==4?4:4*(i%2?t.meta.size():t.state.size()),true,false,true)) return false;
        auto& status=*static_cast<U*>(arrays[4].mapped);
        status=0;
        vk::ParticleGrid g={t.capacity,groups,materials,stride};
        vk::ParticleTransfer prior(ctx);
        if(!pass.begin() || !prior.gather(pass.cmd,g,arrays[0],arrays[1],arrays[4],slices,t.num) || !pass.finish()) return false;
        // Simulate committed attributes differing from user edits. Deliberately
        // poison the live destination so missing relocation copies are visible.
        for(U j=0;j<4;++j)
        {
            const auto& v=j%2?t.meta:t.state;
            std::memcpy(arrays[j].mapped,v.data(),4*v.size());
        }
        std::memset(arrays[2].mapped,0xdd,16*t.live);
        std::memset(static_cast<U*>(arrays[2].mapped)+4*t.capacity,0xdd,16*t.live);
        std::memset(arrays[3].mapped,0xdd,4*(1+t.live));
        auto gather=[&]() { return transfer.gather(pass.cmd,g,arrays[2],arrays[3],arrays[4],slices,t.num,&prior); };
        auto matches=[&](const Transfers& ref) {
            for(U i=0;i<t.num;++i)
            {
                const U* src=ref.user.data()+t.start[i];
                const U n=t.maxCount(i);
                const auto& s=slices[i];
                if(std::memcmp(s.positions.mapped,src,16*n) || std::memcmp(s.velocities.mapped,src+4*n,16*n) ||
                   std::memcmp(s.phases.mapped,src+8*n,4*n) ||
                   (s.rest.handle && std::memcmp(s.rest.mapped,src+t.restStart(i),16*n))) return false;
            }
            return true;
        };
        if(!pass.begin()) return false;
        const auto backup=slices[1];
        slices[1].id=slices[0].id;
        if(gather()) return false;
        slices[1]=backup;
        slices[1].positions.handle=slices[2].phases.handle;
        const bool overlap=gather();
        slices[1]=backup;
        if(overlap) return false;
        slices[1].velocities.memory=slices[0].velocities.memory;
        const bool aliased=gather();
        slices[1]=backup;
        if(aliased) return false;
        slices[1].count=slices[1].capacity+1;
        if(gather()) return false;
        slices[1]=backup;
        g.capacity=t.live-1;
        if(gather()) return false;
        g.capacity=t.capacity;
        if(!gather() || transfer.count()!=t.live) return false;
        for(U i=0;i<t.num;++i) if(transfer.offset(i)!=t.offset[i]) return false;
        vkCmdFillBuffer(pass.cmd,arrays[4].handle,0,4,0x100);
        transfer.publish();
        if(!pass.finish() || status!=0x100 || !matches(t) ||
           std::memcmp(arrays[2].mapped,expected.state.data(),4*t.state.size()) ||
           std::memcmp(arrays[3].mapped,expected.meta.data(),4*t.meta.size())) return false;
        status=0;
        if(!pass.begin() || !gather()) return false;
        transfer.publish();
        if(!pass.finish() || !matches(expected)) return false;

        // Move an unchanged slice backward, reorder two and grow another.
        // Poison the source user data so a full re-upload cannot pass.
        for(auto& s:slices)
        {
            s.flags=0;
            std::memset(s.positions.mapped,0xbb,16*s.capacity);
            std::memset(s.velocities.mapped,0xcc,16*s.capacity);
            std::memset(s.phases.mapped,0xdd,4*s.capacity);
        }
        slices[2].count=0;
        ++slices[3].count;
        std::swap(slices[6],slices[9]);
        if(!pass.begin() || !prior.gather(pass.cmd,g,arrays[0],arrays[1],arrays[4],slices,t.num,&transfer)) return false;
        prior.publish();
        if(!pass.finish() || prior.count()!=t.live-30) return false;
        for(U i=0;i<t.num;++i)
        {
            const auto& s=slices[i];
            const U old=(1009-s.id)/17,n=std::min(t.counts[old],s.count);
            if(std::memcmp(s.positions.mapped,expected.state.data()+4*t.offset[old],16*n) ||
               std::memcmp(s.velocities.mapped,expected.state.data()+4*(t.capacity+t.offset[old]),16*n) ||
               std::memcmp(static_cast<U*>(arrays[1].mapped)+1+prior.offset(i),expected.meta.data()+1+t.offset[old],4*n)) return false;
        }
        if(static_cast<U*>(arrays[1].mapped)[prior.offset(3)+34]!=0xdddddddd ||
           static_cast<U*>(slices[3].positions.mapped)[4*33]!=0xbbbbbbbb) return false;
        std::printf("Particle transfers: %u buffers, %u active, CUDA match, masked failure and relocation passed\n",t.num,t.live);
        return true;
    }
};
