// SPDX-License-Identifier: Apache-2.0
struct FrameChecks
{
    vk::ParticleFrame pass;
    U spinErrors[2]={},spinChecks[2]={},moving[2]={};
    U differences[3]={},checks[3]={},cases=0;
    explicit FrameChecks(vk::Context& ctx):pass(ctx) {}
    struct Fixture
    {
        VkDevice device;
        vk::Buffer buffers[7];
        explicit Fixture(VkDevice d):device(d) {}
        ~Fixture() { for(auto& b:buffers) b.destroy(device); }
    };
    bool rejection(const Case& c,Fixture& fixture,vk::ParticleGrid g,const vk::ParticleMotion& m)
    {
        const U n=c.n,last=n-1;
        auto& buffers=fixture.buffers;
        for(U code:{1u,2u,4u,8u,16u,32u,64u,128u,256u,0u})
        {
            auto sorted=c.sorted,meta=c.meta,work=c.corrections();
            // Choose a dynamic lane to ensure that integration will read
            // its correction. Duplicate the origin of another sorted lane.
            U i=last;
            while(i && sorted[4*i+3]==0) --i;
            if(!i) return false;
            g.flags=code==16?1:3;
            if(code==1) meta[0]=n+1;
            if(code==2) sorted[16*n+i]=groups;
            if(code==4) meta[1+n+groups+stride*meta[1+n+(sorted[16*n+i]&0xfffffu)]+1]=word(-1.f);
            if(code==8) sorted[4*n+4*i]=word(INFINITY);
            if(code==16)
            {
                sorted[4*n+4*i+3]=word(1.f);
                sorted[4*n+4*i]=word(INFINITY);
            }
            if(code==32) sorted[19*n+i]=sorted[19*n];
            if(code==64) sorted[12*n+4*i]=word(INFINITY);
            if(code==128) work[4+4*i]=word(INFINITY);
            if(code==256) work[0]=code;
            const void* src[]={sorted.data(),meta.data(),c.state.data(),work.data()};
            for(U b=0;b<4;++b) std::memcpy(buffers[b].mapped,src[b],size_t(buffers[b].size));
            if(!pass.begin() || !pass.prepare(pass.cmd,g,m,buffers[0],buffers[1],buffers[2],buffers[3])) return false;
            if(code<16 && !pass.step(true)) return false;
            if(!pass.finalizeVelocity() || !pass.integrate()) return false;
            VkMemoryBarrier barrier={};
            barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
            barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                                 0,1,&barrier,0,nullptr,0,nullptr);
            if(!pass.finish()) return false;
            auto* result=static_cast<const U*>(buffers[3].mapped);
            if(result[0]!=code)
            {
                std::printf("Particle frame guard expected %u got %u\n",code,result[0]);
                return false;
            }
            if(code)
            {
                work[0]=code;
                if(code!=256) work[1]=code;
                for(U b=0;b<4;++b)
                    if(std::memcmp(buffers[b].mapped,src[b],size_t(buffers[b].size))) return false;
            }
            else if(!std::memcmp(buffers[2].mapped,c.state.data(),16*c.state.size())) return false;
        }
        std::puts("Particle frame guards: 9 rejected inputs and recovery passed");
        return true;
    }
    bool run(const Case& c,std::istream& input,vk::ParticleDensity& density)
    {
        if(c.diffuse()) return true;
        ++cases;
        const U n=c.n;
        vk::ParticleGrid g={n,groups,materials,stride,c.x(),c.y(),c.z(),c.mode,c.gravity.x,c.gravity.y,c.gravity.z,c.dt,c.cell};
        vk::ParticleMotion m={c.step(),c.maxVelocity(),c.mixing(),c.epsilon(),c.locks()};
        auto work=c.corrections();
        const size_t segment=64*n,bytes=segment*(c.steps()+2)+4*work.size();
        const size_t sizesInBytes[]={4*c.sorted.size(),4*c.meta.size(),16*c.state.size(),4*work.size(),bytes};
        const void* initial[]={c.sorted.data(),c.meta.data(),c.state.data(),work.data()};
        Fixture fixture(pass.device);
        auto& buffers=fixture.buffers;
        for(U i=0;i<5;++i)
        {
            if(!buffers[i].create(pass.ctx,sizesInBytes[i],true,false,true)) return false;
            if(i<4) std::memcpy(buffers[i].mapped,initial[i],sizesInBytes[i]);
        }
        if(!buffers[5].create(pass.ctx,4*c.neighbors.size(),true,false,true) ||
           !buffers[6].create(pass.ctx,4*c.fluid.size(),true,false,true)) return false;
        std::memcpy(buffers[5].mapped,c.neighbors.data(),4*c.neighbors.size());
        std::memset(buffers[6].mapped,0,4*c.fluid.size());
        auto prepare=[&]() { return pass.prepare(pass.cmd,g,m,buffers[0],buffers[1],buffers[2],buffers[3]); };
        if(!pass.init() || !pass.begin()) return false;
        if(pass.prepare(pass.cmd,g,m,buffers[0],buffers[1],buffers[0],buffers[3])) return false;
        buffers[3].size-=20;
        if(prepare()) return false;
        buffers[3].size+=20;
        if(!prepare()) return false;
        const vk::ParticleFluid f={c.radius(),c.restOffset(),c.restDensity(),c.surfaceScale(),
            c.spiky1(),c.spiky2(),c.lambda(),c.boundary(),c.potentials(),c.disabled()};
        vk::ParticlePredict::Neighborhood job={buffers[5],c.limit(),.0625f,c.hasRest()};
        if(!density.velocity(pass.cmd,g,f,buffers[0],buffers[1],job,buffers[6])) return false;
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
        VkDeviceSize offset=0;
        const auto snapshot=[&](U src,size_t size) {
            vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,1,&b,0,nullptr,0,nullptr);
            const VkBufferCopy copy={0,offset,size};
            vkCmdCopyBuffer(pass.cmd,buffers[src].handle,buffers[4].handle,1,&copy);
            offset+=size;
        };
        for(U i=0;i<c.steps();++i)
        {
            if(!pass.step(i==0)) return false;
            snapshot(0,segment);
        }
        if(!pass.finalizeVelocity()) return false;
        snapshot(0,segment);
        if(!pass.integrate()) return false;
        snapshot(2,segment);
        snapshot(3,4*work.size());
        b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        if(!pass.finish() || offset!=bytes) return false;
        std::vector<U> curl(8*n);
        if(!input.read(reinterpret_cast<char*>(curl.data()),32*n)) return false;
        const auto* spin=static_cast<const U*>(buffers[6].mapped);
        if(spin[0]) return false;
        for(U j=0;j<8*n;++j)
        {
            const U k=j/(4*n),actual=spin[4+4*groups+8*n+j];
            ++spinChecks[k];
            moving[k]+=j%4!=3 && (actual&0x7fffffffu)!=0;
            if(actual!=curl[j] && spinErrors[k]++<5)
                std::printf("Curl n=%u m=%u i=%u %08x vs %08x\n",n,c.mode,j,actual,curl[j]);
        }
        const auto* result=static_cast<const U*>(buffers[4].mapped);
        std::vector<U> ref(bytes/4);
        if(!input.read(reinterpret_cast<char*>(ref.data()),bytes)) return false;
        for(U i=0;i<ref.size();++i)
        {
            const U stage=i/(16*n),k=stage<c.steps()?0:stage==c.steps()?1:2;
            ++checks[k];
            if(result[i]!=ref[i] && differences[k]++<5)
                std::printf("Frame n=%u m=%u stage=%u i=%u %08x vs %08x\n",n,c.mode,stage,i%(16*n),result[i],ref[i]);
        }
        if(std::memcmp(initial[1],buffers[1].mapped,sizesInBytes[1]) ||
           std::memcmp(c.sorted.data()+16*n,static_cast<U*>(buffers[0].mapped)+16*n,sizesInBytes[0]-segment) ||
           std::memcmp(c.state.data()+4*n,static_cast<V*>(buffers[2].mapped)+4*n,16)) return false;
        if(c.n==129 && c.mode==3 && !rejection(c,fixture,g,m)) return false;
        return true;
    }
    bool report() const
    {
        std::printf("Particle frame: %u cases, step %u/%u, finalize %u/%u, integration %u/%u differ\n",
            cases,differences[0],checks[0],differences[1],checks[1],differences[2],checks[2]);
        std::printf("Particle vorticity: %u/%u curls, %u/%u impulses differ, %u and %u nonzero xyz\n",
            spinErrors[0],spinChecks[0],spinErrors[1],spinChecks[1],moving[0],moving[1]);
        return moving[0] && moving[1] && !spinErrors[0] && !spinErrors[1] && cases==32 && !differences[0] && !differences[1] && !differences[2];
    }
};
