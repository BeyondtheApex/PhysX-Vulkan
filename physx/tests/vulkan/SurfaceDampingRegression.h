// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceDamping.h"
#include <vector>
#include <fstream>
#include <cmath>

static bool surfaceDamping(vk::Context& ctx,const std::string& path)
{
    using U=PxU32;
    struct Test
    {
        vk::SurfaceDamping pass;
        vk::Buffer state,model,delta,status,captures;
        explicit Test(vk::Context& c):pass(c) {}
        ~Test()
        {
            for(auto* b:{&state,&model,&delta,&status,&captures}) b->destroy(pass.device);
        }
    } t(ctx);
    auto& pass=t.pass;
    std::ifstream in(path.substr(0,path.find_last_of("/\\")+1)+"surface-damping-v1.ref",std::ios::binary);
    if(!in || !pass.init()) return false;
    U checked=0,changed=0,over=0;
    float peak=0;
    for(U mode=0;mode<64;++mode)
    {
        U n,tris,pairs;
        float dt;
        if(!in.read(reinterpret_cast<char*>(&n),4) || !in.read(reinterpret_cast<char*>(&tris),4) ||
           !in.read(reinterpret_cast<char*>(&pairs),4) || !in.read(reinterpret_cast<char*>(&dt),4) ||
           !n || n>4100 || !tris || tris>2050 || pairs>1025) return false;
        const U bytes=16*n,size=32*(tris+pairs);
        if(!t.state.create(ctx,2*bytes,true) || !t.model.create(ctx,size,true) || !t.delta.create(ctx,bytes,false) ||
           !t.status.create(ctx,32,true) || !t.captures.create(ctx,4*bytes,true)) return false;
        std::memset(t.status.mapped,0,32);
        if(!in.read(static_cast<char*>(t.state.mapped),2*bytes) ||
           !in.read(static_cast<char*>(t.model.mapped),size) || !pass.begin()) return false;
        auto snap=[&](U row,vk::Buffer& from,U start){
            const VkBufferCopy region={start,bytes*row,bytes};
            vkCmdCopyBuffer(pass.cmd,from.handle,t.captures.handle,1,&region);
        };
        if(pass.prepare(pass.cmd,n,tris,pairs,dt,t.state,t.model,t.state,t.status) ||
           !pass.prepare(pass.cmd,n,tris,pairs,dt,t.state,t.model,t.delta,t.status) ||
           pass.apply() || pass.bend() || !pass.plane()) return false;
        snap(0,t.delta,0);
        if(pass.plane() || !pass.bend()) return false;
        snap(1,t.delta,0);
        if(pass.bend() || !pass.apply() || pass.apply()) return false;
        snap(2,t.state,bytes);
        snap(3,t.delta,0);
        if(!pass.finish() || *static_cast<const U*>(t.status.mapped)) return false;
        std::vector<float> ref(16*n);
        if(!in.read(reinterpret_cast<char*>(ref.data()),4*bytes)) return false;
        const float* got=static_cast<const float*>(t.captures.mapped);
        for(U j=0;j<16*n;++j)
        {
            ++checked;
            float d=std::fabs(got[j]-ref[j]);
            if(!std::isfinite(d)) return false;
            if(!d) continue;
            ++changed;
            peak=PxMax(peak,d);
            if(d>1.e-5f || j%4==3 || j>=12*n)
            {
                if(++over<=12) std::printf("Surface damping mismatch %u stage %u word %u got %.9g expected %.9g\n",
                                          mode,j/(4*n),j%(4*n),got[j],ref[j]);
            }
        }
        if(mode<2)
        {
            auto* mesh=static_cast<U*>(t.model.mapped);
            if(!mode) mesh[0]=n;
            else mesh[4*(tris+pairs)]=0x7fc00000;
            if(!pass.begin() || !pass.prepare(pass.cmd,n,tris,pairs,dt,t.state,t.model,t.delta,t.status) ||
               !pass.plane() || !pass.bend() || !pass.apply() || !pass.finish() ||
               !(*static_cast<const U*>(t.status.mapped)&64u)) return false;
        }
        for(auto* b:{&t.state,&t.model,&t.delta,&t.status,&t.captures}) b->destroy(pass.device);
    }
    std::printf("Surface damping: %u words, %u differences, %u failures, max %.9g\n",checked,changed,over,peak);
    return checked==811584 && !over && in.peek()==std::char_traits<char>::eof() && !in.bad();
}
