// SPDX-License-Identifier: Apache-2.0
#pragma once
static bool testD6(vk::Context& ctx,std::istream& reference)
{
    constexpr unsigned count=729*4+4,capacity=count*20;
    Inputs buffers(ctx);
    vk::TgsD6 pass(ctx);
    if(!buffers.v.create(ctx,count*(sizeof(vk::TgsJointInput)+sizeof(vk::TgsD6Input))+capacity*sizeof(Px1DConstraint),true) ||
       !buffers.r.create(ctx,count*(2*sizeof(vk::TgsPrepBody)+sizeof(vk::TgsManifold)),true) ||
       !buffers.m.create(ctx,16,true)) return false;
    auto* jobs=static_cast<vk::TgsJointInput*>(buffers.v.mapped);
    auto* rows=reinterpret_cast<Px1DConstraint*>(jobs+count);
    auto* packets=reinterpret_cast<vk::TgsD6Input*>(rows+capacity);
    auto* frames=static_cast<vk::TgsPrepBody*>(buffers.r.mapped);
    auto* owners=reinterpret_cast<vk::TgsManifold*>(frames+2*count);
    auto* status=static_cast<PxU32*>(buffers.m.mapped);
    std::memset(buffers.v.mapped,0xcc,size_t(buffers.v.size));
    std::memset(buffers.r.mapped,0,size_t(buffers.r.size));
    auto read=[&](void* dst,size_t bytes) { return bool(reference.read(static_cast<char*>(dst),std::streamsize(bytes))); };
    if(!read(frames,2*count*sizeof(*frames))) return false;
    std::vector<vk::TgsJointInput> expected(count);
    std::vector<Px1DConstraint> raw(capacity);
    for(unsigned i=0;i<count;++i) {
        auto& e=expected[i];
        if(!read(packets[i].data,sizeof(packets[i].data)) || !read(&e,sizeof(e)) || e.first!=20*i || e.count>20 ||
           !read(&raw[20*i],e.count*sizeof(*rows))) return false;
        unsigned id=count-i-1;
        packets[i].job=id;
        jobs[id]={{0,0,0,123},{0,0,0,456},{},20*i,0,e.flags,0};
        auto& m=owners[id];
        m.bodyA=2*i;
        m.bodyB=2*i+1;
        m.flags=vk::TgsJointHeader::Joint;
        m.jointIndex=id;
    }
    const vk::JointStream stream={buffers.v,buffers.r,count,capacity,1.f/64,256,1,0.5f,count};
    auto invalid=stream;
    invalid.rows--;
    if(pass.prepare(invalid,buffers.m,2*count) || pass.prepare(stream,buffers.m,2*count+1)) return false;
    if(!pass.prepare(stream,buffers.m,2*count)) return false;
    auto run=[&]() {
        status[0]=0;
        if(!pass.begin()) return false;
        pass.record(pass.cmd,0);
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        return pass.finish();
    };
    if(!run() || status[0]) return false;
    unsigned total=0,different=0,errors=0,at=0,field=0;
    float worst=0;
    auto compare=[&](const void* a,const void* b,unsigned n,unsigned i) {
        float x[18],y[18];
        std::memcpy(x,a,n*4);
        std::memcpy(y,b,n*4);
        for(unsigned k=0;k<n;++k) {
            float diff=std::abs(x[k]-y[k]);
            if(diff>worst) { worst=diff; at=i; field=k; }
            if(diff!=0) different++;
            if(!std::isfinite(diff) || diff>2e-6f) {
                if(errors++<4) std::printf("D6 mismatch %u column %u CUDA %.9g Vulkan %.9g\n",i,k,double(x[k]),double(y[k]));
            }
        }
    };
    for(unsigned i=0;i<count;++i) {
        const auto& j=jobs[count-1-i];
        const auto& e=expected[i];
        if(j.count!=e.count || j.first!=e.first || j.flags!=e.flags || owners[count-1-i].count!=e.count) {
            std::printf("D6 descriptor %u, expected %u got %u\n",i,e.count,j.count);
            return false;
        }
        compare(&e,&j,12,i);
        total+=e.count;
        for(unsigned k=0;k<20;k++) {
            const auto& a=raw[20*i+k];
            const auto& b=rows[20*i+k];
            if(k>=e.count) {
                unsigned char guard[80];
                std::memset(guard,0xcc,sizeof(guard));
                if(std::memcmp(guard,&b,sizeof(guard))) return false;
            } else {
                if(a.flags!=b.flags || a.solveHint!=b.solveHint) {
                    std::printf("D6 %u row %u flags/hints %u:%u vs %u:%u\n",i,k,a.flags,a.solveHint,b.flags,b.solveHint);
                    return false;
                }
                compare(&a,&b,18,i);
            }
        }
    }
    std::printf("D6 GPU: %u jobs, %u rows, %u differences, %u errors, max %.9g at %u column %u\n",
                count,total,different,errors,double(worst),at,field);
    for(unsigned failure=0;failure<3;failure++) {
        auto& m=owners[count-1];
        auto copy=m;
        if(failure==0) packets[0].job=count;
        if(failure==1) m.bodyA=2*count;
        if(failure==2) m.jointIndex=0;
        if(!run() || status[0]!=524288) return false;
        packets[0].job=count-1;
        m=copy;
    }
    return !errors;
}
