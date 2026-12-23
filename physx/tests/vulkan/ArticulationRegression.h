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
    explicit DeviceBatch(physx::vk::ArticulationInertia& owner):pass(owner){}
    ~DeviceBatch()
    {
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
