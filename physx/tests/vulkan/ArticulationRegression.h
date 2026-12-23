// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ArticulationInertia.h"
#include "ArticulationCases.h"
#include <algorithm>
#include <istream>
#include <cstdio>
#include <cstring>
#include <limits>

namespace regression { namespace articulation {
struct DeviceBatch
{
    physx::vk::ArticulationInertia& pass;
    physx::vk::Buffer ranges,links,dofs,scratch;
    VkQueryPool timestamps=VK_NULL_HANDLE;
    explicit DeviceBatch(physx::vk::ArticulationInertia& owner):pass(owner){}
    ~DeviceBatch()
    {
        if(timestamps) vkDestroyQueryPool(pass.device,timestamps,nullptr);
        ranges.destroy(pass.device);
        links.destroy(pass.device);
        dofs.destroy(pass.device);
        scratch.destroy(pass.device);
    }
    bool init(const Batch& b)
    {
        if(!ranges.create(pass.ctx,b.trees.size()*sizeof(Tree),true) ||
           !links.create(pass.ctx,b.links.size()*sizeof(Link),true) ||
           !dofs.create(pass.ctx,(b.dofs.empty()?1:b.dofs.size())*sizeof(Dof),true) ||
           !scratch.create(pass.ctx,pass.bytes(uint32_t(b.trees.size()),uint32_t(b.links.size()),uint32_t(b.dofs.size()),b.local),true)) return false;
        std::memcpy(ranges.mapped,b.trees.data(),size_t(ranges.size));
        std::memcpy(links.mapped,b.links.data(),size_t(links.size));
        if(!b.dofs.empty()) std::memcpy(dofs.mapped,b.dofs.data(),size_t(dofs.size));
        return true;
    }
    bool bind(const Batch& b,const physx::vk::Buffer& output)
    {
        return pass.prepare(uint32_t(b.trees.size()),uint32_t(b.links.size()),uint32_t(b.dofs.size()),
                            b.gravityDt,b.substeps,b.local,ranges,links,dofs,output);
    }
    bool dispatch(uint32_t expected)
    {
        if(!pass.begin()) return false;
        pass.record(pass.cmd);
        if(!pass.finish()) return false;
        uint32_t status=*static_cast<const uint32_t*>(scratch.mapped);
        if(status!=expected) std::fprintf(stderr,"Inertia status %u expected %u\n",status,expected);
        return status==expected;
    }
    bool resident(const Batch& b,const DeviceBatch& staging)
    {
        using physx::vk::Buffer;
        if(!ranges.create(pass.ctx,staging.ranges.size,false) || !links.create(pass.ctx,staging.links.size,false) ||
           !dofs.create(pass.ctx,staging.dofs.size,false) || !scratch.create(pass.ctx,staging.scratch.size,false) ||
           !bind(b,scratch)) return false;
        uint32_t count=0;
        vkGetPhysicalDeviceQueueFamilyProperties(pass.ctx.physical,&count,nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(pass.ctx.physical,&count,families.data());
        if(pass.ctx.family>=count) return false;
        const uint32_t bits=families[pass.ctx.family].timestampValidBits;
        if(bits)
        {
            VkQueryPoolCreateInfo ci={};
            ci.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            ci.queryType=VK_QUERY_TYPE_TIMESTAMP;
            ci.queryCount=2;
            if(vkCreateQueryPool(pass.device,&ci,nullptr,&timestamps)!=VK_SUCCESS) return false;
        }
        if(!pass.begin()) return false;
        auto copy=[&](const Buffer& from,const Buffer& into)
        {
            VkBufferCopy region={0,0,from.size};
            vkCmdCopyBuffer(pass.cmd,from.handle,into.handle,1,&region);
        };
        copy(staging.ranges,ranges);
        copy(staging.links,links);
        copy(staging.dofs,dofs);
        if(bits) vkCmdResetQueryPool(pass.cmd,timestamps,0,2);
        pass.record(pass.cmd);
        // One warm-up, then consecutive reuse with no intermediate host wait or copy.
        constexpr uint32_t rounds=8;
        if(bits) vkCmdWriteTimestamp(pass.cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps,0);
        for(uint32_t i=0;i<rounds;++i) pass.record(pass.cmd);
        if(bits) vkCmdWriteTimestamp(pass.cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps,1);
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        copy(scratch,staging.scratch);
        if(!pass.finish() || *static_cast<const uint32_t*>(staging.scratch.mapped)) return false;
        if(bits)
        {
            uint64_t stamps[2]={};
            if(vkGetQueryPoolResults(pass.device,timestamps,0,2,sizeof(stamps),stamps,sizeof(uint64_t),
                                     VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT)!=VK_SUCCESS) return false;
            const uint64_t elapsed=(stamps[1]-stamps[0]) & (UINT64_MAX>>(64-bits));
            std::printf("Articulation device local: %zu trees, %zu links, %zu axes, %u repeats, mean %.3f us\n",
                        b.trees.size(),b.links.size(),b.dofs.size(),rounds,
                        double(elapsed)*pass.ctx.properties.limits.timestampPeriod/(1000.0*rounds));
        }
        return true;
    }
    bool invalid(const Batch& b)
    {
        auto small=scratch;
        --small.size;
        if(bind(b,small) ||
           pass.prepare(uint32_t(b.trees.size()),uint32_t(b.links.size()),uint32_t(b.dofs.size()),
                        b.gravityDt,b.substeps,b.local,links,links,dofs,scratch) || !bind(b,scratch)) return false;
        auto* t=static_cast<Tree*>(ranges.mapped);
        auto* l=static_cast<Link*>(links.mapped);
        auto* d=static_cast<Dof*>(dofs.mapped);
        t[0].count=~0u;
        if(!dispatch(BadTree)) return false;
        t[0]=b.trees[0];
        if(b.local)
        {
            // Both ranges fit individually, but the second tree would overwrite the first.
            t[1].first=0;
            if(!dispatch(BadTree)) return false;
            t[1]=b.trees[1];
            d[0].linear.w=-1;
            if(!dispatch(BadNumber)) return false;
            d[0]=b.dofs[0];
        }
        l[2].parent=0;
        if(!dispatch(BadLink)) return false;
        l[2]=b.links[2];
        l[2].dofs=~0u;
        if(!dispatch(BadDof)) return false;
        l[2]=b.links[2];
        d[0].angularSpeed.w=std::numeric_limits<float>::quiet_NaN();
        if(!dispatch(BadNumber)) return false;
        d[0]=b.dofs[0];
        l[2].jointType=1;
        if(!dispatch(BadJoint)) return false;
        l[2]=b.links[2];
        d[0].armatureEffort.x=-1;
        if(!dispatch(BadJoint)) return false;
        d[0]=b.dofs[0];
        l[0].cfmScale=-1;
        if(!dispatch(BadNumber)) return false;
        l[0]=b.links[0];
        l[0].inverseInertiaMass.w=0;
        if(!dispatch(BadMass)) return false;
        l[0]=b.links[0];
        std::memset(scratch.mapped,0xff,size_t(scratch.size));
        return dispatch(0);
    }
};

inline bool run(physx::vk::Context& ctx,std::istream& ref)
{
    physx::vk::ArticulationInertia pass(ctx);
    if(!pass.init()) return false;
    uint32_t compared=0,different=0,links=0,trees=0,bad=0;
    float maxError=0;
    for(unsigned mode=0;mode<batchCount;++mode)
    {
        Batch b(mode);
        DeviceBatch gpu(pass);
        if(!gpu.init(b) || !gpu.bind(b,gpu.scratch) || !gpu.dispatch(0)) return false;
        if((mode==0 || mode==4) && !gpu.invalid(b)) return false;
        if(mode==0 || mode==4 || mode==8)
        {
            std::vector<unsigned char> prior(size_t(gpu.scratch.size));
            std::memcpy(prior.data(),gpu.scratch.mapped,prior.size());
            std::memset(gpu.scratch.mapped,0xff,prior.size());
            DeviceBatch device(pass);
            if(!device.resident(b,gpu) || std::memcmp(prior.data(),gpu.scratch.mapped,prior.size())) return false;
        }
        const size_t n=(size_t(gpu.scratch.size)-16)/4;
        std::vector<float> expected(n);
        if(!ref.read(reinterpret_cast<char*>(expected.data()),n*4)) return false;
        const auto* result=static_cast<const float*>(gpu.scratch.mapped)+4;
        for(size_t i=0;i<n;++i)
        {
            const float x=result[i],y=expected[i];
            const float error=std::abs(x-y)/std::max(1.f,std::abs(y));
            if(x!=y) ++different;
            maxError=std::max(maxError,error);
            if(!std::isfinite(x) || !std::isfinite(y) || x!=y)
            {
                if(++bad<=12)
                    std::fprintf(stderr,"Inertia mode %u slot %zu: %.9g vs CUDA %.9g\n",mode,i,double(x),double(y));
            }
        }
        compared+=uint32_t(n);
        links+=uint32_t(b.links.size());
        trees+=uint32_t(b.trees.size());

        if(std::memcmp(gpu.links.mapped,b.links.data(),size_t(gpu.links.size)) ||
           std::memcmp(gpu.ranges.mapped,b.trees.data(),size_t(gpu.ranges.size)) ||
           (!b.dofs.empty() && std::memcmp(gpu.dofs.mapped,b.dofs.data(),size_t(gpu.dofs.size)))) return false;
    }
    std::printf("Articulation inertia: %u trees, %u links, %u/%u differences, max scaled %.9g, %u failures\n",
                trees,links,different,compared,double(maxError),bad);
    return bad==0;
}
} }
