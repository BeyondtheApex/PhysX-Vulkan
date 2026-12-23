// SPDX-License-Identifier: Apache-2.0
// Use a mapped fixture to vary unused slots independently of self collision.
// Batch exercises the same shaders on device-local allocations.
struct FluidFixture
{
    vk::ParticleDensity& density;
    vk::Buffer buffers[5];
    explicit FluidFixture(vk::ParticleDensity& pass):density(pass) {}
    ~FluidFixture() { for(auto& b:buffers) b.destroy(density.device); }

    bool run()
    {
        const U sizesInWords[]={51,20,4,21,61};
        for(U i=0;i<5;++i)
        {
            if(!buffers[i].create(density.ctx,4*sizesInWords[i],true,false,true)) return false;
            std::memset(buffers[i].mapped,0,4*sizesInWords[i]);
        }
        auto words=[&](U i) { return static_cast<U*>(buffers[i].mapped); };
        U* grid=words(0),*meta=words(1),*prior=words(2),*contacts=words(3),*result=words(4);
        const V particles[]={{0,0,0,1},{.5f,0,0,1},{4,0,0,1},{0,0,0,0},{1,0,0,0},{2,0,0,0}};
        std::memcpy(grid,particles,sizeof(particles));
        grid[48]=0x400000;
        meta[0]=3;
        contacts[12]=1;
        contacts[18]=1;
        constexpr U base=8,extent=base+8*3;
        constexpr U marker=0x5a5a5a5a;
        std::fill(result+3,result+61,marker);
        vk::ParticleGrid g={3,1,1,15,4,4,4,0,0,0,0,.01f,1};
        vk::ParticleFluid f={1,.25f,.125f,1,1,1,1,0,true,false};
        vk::ParticlePredict::Neighborhood job={buffers[3],2,.0625f,false};
        const auto record=[&]() {
            return density.record(density.cmd,g,f,buffers[0],buffers[1],buffers[2],job,buffers[4]);
        };
        const auto execute=[&]() {
            if(!density.begin() || !record()) return false;
            VkMemoryBarrier b={};
            b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
            b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(density.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                                 0,1,&b,0,nullptr,0,nullptr);
            return density.finish();
        };
        // 0.25 unnormalized density minus the positive rest density, unit lambda.
        for(U padding:{1u,2u,0xffffffffu})
        {
            contacts[15]=padding;
            if(!execute() || result[0] || result[base+18]!=word(.125f) ||
               result[base+12]!=word(2.f) || result[base+13]!=word(.5f)) return false;
        }
        // Exact coincident positions contribute to density without a gradient.
        grid[4]=word(0.f);
        if(!execute() || result[0] || result[base+18]!=word(.875f) || result[base+12]!=0) return false;
        grid[4]=word(.5f);
        const std::vector<U> saved(result+3,result+extent);
        for(U code:{16u,512u,1024u,2048u,4096u,8192u,16384u,32768u,65536u})
        {
            result[0]=0;
            prior[0]=code==16?16:0;
            meta[0]=code==65536?4:3;
            meta[4]=code==512?1:0;
            meta[5+8]=code==1024?word(INFINITY):0;
            grid[48]=0x400000u+(code==2048?1:0);
            f.boundary=code==4096?1.f:0.f;
            result[base+21]=code==4096?word(INFINITY):marker;
            contacts[18]=code==8192?3:1;
            contacts[12]=code==16384?3:1;
            grid[16]=code==32768?word(INFINITY):word(1.f);
            if(!execute() || result[0]!=code) return false;
            if(code==4096 && result[base+21]!=word(INFINITY)) return false;
            result[base+21]=marker;
            if(!std::equal(saved.begin(),saved.end(),result+3)) return false;
            for(U i=57;i<61;++i) if(result[i]!=marker) return false;
        }
        meta[0]=3;
        result[0]=0;
        if(!execute() || result[0] || result[base+12]!=word(2.f)) return false;
        std::puts("Particle density guards: 3 padding patterns, coincidence, 9 rejections and recovery passed");
        return true;
    }
};
