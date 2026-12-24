// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceMembrane.h"
#include <vector>
#include <fstream>
#include <cmath>

static bool surfaceMembrane(vk::Context& ctx,const std::string& path)
{
    using U=PxU32;
    struct Test
    {
        vk::SurfaceMembrane pass;
        vk::Buffer state,lambda,status,captures;
        explicit Test(vk::Context& c):pass(c) {}
        ~Test()
        {
            for(auto* b:{&state,&lambda,&status,&captures}) b->destroy(pass.device);
        }
    } t(ctx);
    auto& pass=t.pass;
    std::ifstream in(path.substr(0,path.find_last_of("/\\")+1)+"surface-membrane-v1.ref",std::ios::binary);
    if(!in || !pass.init()) return false;
    U checked=0,changed=0,over=0;
    float peak=0;
    for(U mode=0;mode<32;++mode)
    {
        U n,tris,tgs;
        float dt;
        if(!in.read(reinterpret_cast<char*>(&n),4) || !in.read(reinterpret_cast<char*>(&tris),4) ||
           !in.read(reinterpret_cast<char*>(&tgs),4) || !in.read(reinterpret_cast<char*>(&dt),4) ||
           !n || n>4100 || !tris || tris>2050 || tgs!=mode%2) return false;
        const U bytes=48*n,size=48*tris,row=bytes+8*tris;
        if(!t.state.create(ctx,bytes,true) || !t.lambda.create(ctx,8*tris,false) ||
           !t.status.create(ctx,32,true) || !t.captures.create(ctx,8*row,true)) return false;
        std::memset(t.status.mapped,0,32);
        vk::SurfacePlan plan(ctx);
        std::vector<U> topology(size/4);
        if(!in.read(static_cast<char*>(t.state.mapped),bytes) ||
           !in.read(reinterpret_cast<char*>(topology.data()),size) || !pass.begin()) return false;
        const U ends[]={tris/2,tris};
        if(!mode)
        {
            const U old=topology[0];
            topology[0]=topology[1];
            if(plan.build(pass.cmd,n,tris,0,topology.data(),size,ends,2)) return false;
            topology[0]=old;
            if(plan.build(pass.cmd,n,tris,0,topology.data(),size,ends+1,1)) return false;
        }
        if(!plan.build(pass.cmd,n,tris,0,topology.data(),size,ends,2) ||
           !pass.prepare(pass.cmd,plan,tgs!=0,dt,t.state,t.lambda,t.status) ||
           pass.partition(tris) || pass.partition(0)) return false;
        for(U stage=0;stage<8;++stage)
        {
            if(!pass.partition(stage%2?tris:tris/2)) return false;
            const VkBufferCopy state={0,row*stage,bytes};
            const VkBufferCopy lambda={0,row*stage+bytes,8*tris};
            vkCmdCopyBuffer(pass.cmd,t.state.handle,t.captures.handle,1,&state);
            vkCmdCopyBuffer(pass.cmd,t.lambda.handle,t.captures.handle,1,&lambda);
        }
        if(!pass.finish() || *static_cast<const U*>(t.status.mapped)) return false;
        plan.complete();
        std::vector<float> ref(2*row);
        if(!in.read(reinterpret_cast<char*>(ref.data()),8*row)) return false;
        const float* got=static_cast<const float*>(t.captures.mapped);
        for(U j=0;j<2*row;++j)
        {
            ++checked;
            float d=std::fabs(got[j]-ref[j]);
            if(!std::isfinite(d)) return false;
            if(!d) continue;
            ++changed;
            peak=PxMax(peak,d);
            U w=j%(row/4);
            if(d>1.e-5f || (w<12*n && w%4==3) || (w>=12*n && tgs))
            {
                if(++over<=12) std::printf("Surface membrane mismatch %u stage %u word %u got %.9g expected %.9g\n",
                                          mode,j/(row/4),w,got[j],ref[j]);
            }
        }
        for(auto* b:{&t.state,&t.lambda,&t.status,&t.captures}) b->destroy(pass.device);
    }
    std::printf("Surface membrane: %u words, %u differences, %u failures, max %.9g\n",checked,changed,over,peak);
    return checked==2280928 && !over && in.peek()==std::char_traits<char>::eof() && !in.bad();
}
