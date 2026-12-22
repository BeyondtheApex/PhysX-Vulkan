// SPDX-License-Identifier: Apache-2.0
#pragma once

bool runPrimitives(vk::Context& ctx,std::istream& ref)
{
    vk::PrimitiveNphase pass(ctx);
    if(!pass.init()) return false;
    auto cmd=pass.cmd;
    ContactStats stats;
    unsigned total=0,single=0,dual=0,touches=0,patches=0,types=0;
    {
        DeviceBuffers empty(ctx);
        auto* d=empty.device;
        const uint32_t dirty=0xffffffffu;
        vk::PrimitiveStream none={d[0],d[1],d[2],d[3],0,0,0,0};
        if(!pass.begin() || !empty.upload(cmd,3,&dirty,4) || !pass.record(cmd,none)) return false;
        barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
        empty.download(cmd,3,3);
        barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
        if(!pass.finish() || *static_cast<const uint32_t*>(empty.host[3].mapped)!=0) return false;
    }
    auto submit=[&](DeviceBuffers& io,regression::primitive::Case& c,bool first,unsigned expectedStatus) {
        const auto bytes=c.pack();
        const auto n=uint32_t(c.pairs.size());
        auto* d=io.device;
        auto* h=io.host;
        if(!pass.begin() || !io.upload(cmd,0,bytes.data(),bytes.size()) ||
           !io.upload(cmd,1,c.poses.data(),c.poses.size()*sizeof(c.poses[0])) ||
           !io.upload(cmd,2,first ? c.results.data() : nullptr,c.results.size()*sizeof(c.results[0])) ||
           !io.upload(cmd,3,nullptr,4)) return false;
        vk::PrimitiveStream input={d[0],d[1],d[2],d[3],n,uint32_t(c.shapes.size()),
                                   uint32_t(c.materials.size()),uint32_t(c.poses.size())};
        if(first)
        {
            vk::PrimitiveStream alias={d[0],d[1],d[2],d[2],n,input.shapes,input.materials,input.transforms};
            vk::PrimitiveStream shortStream={d[0],d[1],d[2],d[3],n+1,input.shapes,input.materials,input.transforms};
            if(pass.record(cmd,alias) || pass.record(cmd,shortStream)) return false;
        }
        if(!pass.record(cmd,input)) return false;
        constexpr auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,copy=VK_PIPELINE_STAGE_TRANSFER_BIT;
        barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,copy,VK_ACCESS_TRANSFER_READ_BIT);
        for(unsigned i=0;i<4;++i) io.download(cmd,i,i);
        barrier(cmd,copy,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
        if(!pass.finish()) return false;
        const auto code=*static_cast<const uint32_t*>(h[3].mapped);
        if(code!=expectedStatus || !checkBytes(h[0].mapped,bytes.data(),bytes.size(),"NP pairs/shapes") ||
           !checkBytes(h[1].mapped,c.poses.data(),h[1].size,"NP transforms"))
        {
            std::fprintf(stderr,"Primitive status %u expected %u\n",code,expectedStatus);
            return false;
        }
        if(expectedStatus) return checkBytes(h[2].mapped,c.results.data(),h[2].size,"NP rejected result");
        if(!ref.read(reinterpret_cast<char*>(c.results.data()),h[2].size)) return false;
        const auto* actual=static_cast<const vk::PrimitiveContact*>(h[2].mapped);
        for(unsigned i=0;i<n;++i)
        {
            auto& r=c.results[i];
            const auto& a=actual[i];
            if(a.count!=r.count)
            {
                std::fprintf(stderr,"Primitive %u count CUDA=%u Vulkan=%u\n",i,r.count,a.count);
                return false;
            }
            if(a.count)
            {
                stats.vector(a.normalRestitution,r.normalRestitution,"normal",i);
                for(unsigned j=0;j<a.count;++j)
                {
                    stats.vector(a.points[j],r.points[j],"point",i);
                    stats.sample(a.points[j].w,r.points[j].w,"separation",i);
                    r.points[j].w=a.points[j].w;
                }
                types|=1u<<(i%12);
            }
            if(!stats.valid || !checkBytes(&a,&r,sizeof(a),"NP contact"))
            {
                std::fprintf(stderr,"Primitive %u of %u global %u\n",i,n,total);
                return false;
            }
            ++total;
            single+=a.count==1;
            dual+=a.count==2;
            touches+=a.touchChanged;
            patches+=a.patchChanged;
        }
        return true;
    };
    for(unsigned fault=0;fault<6;++fault)
    {
        DeviceBuffers io(ctx);
        regression::primitive::Case c(129);
        unsigned status=1;
        if(fault==0) c.pairs.back().shape0=uint32_t(c.shapes.size());
        if(fault==1) c.pairs.back().transform1=uint32_t(c.poses.size());
        if(fault==2) c.shapes.back().material=uint32_t(c.materials.size());
        if(fault==3) { c.shapes.back().type=4; status=2; }
        if(fault==4) { c.poses.back().rotation={}; status=4; }
        if(fault==5) { c.materials[0].dampingMode=4; status=8; }
        if(!submit(io,c,true,status)) return false;
    }
    for(auto n:regression::primitive::sizes)
    {
        DeviceBuffers io(ctx);
        regression::primitive::Case c(n);
        for(unsigned step=0;step<regression::primitive::steps;++step)
        {
            c.setPoses(step);
            if(!submit(io,c,step==0,0)) return false;
        }
    }
    std::printf("Primitive narrowphase: %u pairs, %u single, %u double, %u touch and %u patch changes, 6 faults, max abs %.9g\n",
                total,single,dual,touches,patches,double(stats.maxAbs));
    return single && dual && single+dual<total && types==4095 && patches && touches && stats.valid;
}
