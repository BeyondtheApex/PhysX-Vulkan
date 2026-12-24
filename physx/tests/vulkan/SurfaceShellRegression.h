// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceShell.h"
#include <vector>
#include <fstream>
#include <cmath>

static bool surfaceShell(vk::Context& ctx,const std::string& path)
{
    using U=PxU32;
    struct Test
    {
        vk::SurfaceShell pass;
        vk::Buffer state,lambda,status,captures;
        explicit Test(vk::Context& c):pass(c) {}
        ~Test()
        {
            for(auto* b:{&state,&lambda,&status,&captures}) b->destroy(pass.device);
        }
    } t(ctx);
    auto& pass=t.pass;
    std::ifstream in(path.substr(0,path.find_last_of("/\\")+1)+"surface-shell-v1.ref",std::ios::binary);
    if(!in || !pass.init()) return false;
    U checked=0,changed=0,over=0;
    float peak=0;
    for(U mode=0;mode<64;++mode)
    {
        U n,pairs,copies,flags;
        float dt;
        if(!in.read(reinterpret_cast<char*>(&n),4) || !in.read(reinterpret_cast<char*>(&pairs),4) ||
           !in.read(reinterpret_cast<char*>(&copies),4) || !in.read(reinterpret_cast<char*>(&flags),4) || !in.read(reinterpret_cast<char*>(&dt),4) ||
           !n || n>1542 || !pairs || pairs>514 || copies>2056 || flags!=mode%4) return false;
        const U bytes=48*n,size=112*pairs+4*n,row=bytes+20*pairs,base=64*pairs+16*copies;
        if(!t.state.create(ctx,bytes,true) || !t.lambda.create(ctx,base+32*pairs,false) ||
           !t.status.create(ctx,32,true) || !t.captures.create(ctx,4*row,true)) return false;
        std::memset(t.status.mapped,0,32);
        vk::SurfacePlan plan(ctx);
        std::vector<U> topology(size/4);
        if(!in.read(static_cast<char*>(t.state.mapped),bytes) ||
           !in.read(reinterpret_cast<char*>(topology.data()),size) || !pass.begin()) return false;
        const U ends[]={pairs/2,pairs};
        if(!mode)
        {
            const U baseIndex=4*pairs;
            const U old=topology[baseIndex];
            topology[baseIndex]=topology[baseIndex+1];
            if(plan.build(pass.cmd,n,pairs,copies,topology.data(),size,ends,2)) return false;
            topology[baseIndex]=0;
            if(plan.build(pass.cmd,n,pairs,copies,topology.data(),size,ends,2)) return false;
            topology[baseIndex]=old;
        }
        if(!plan.build(pass.cmd,n,pairs,copies,topology.data(),size,ends,2) ||
           !pass.prepare(pass.cmd,plan,flags,dt,t.state,t.lambda,t.status) ||
           pass.partition(pairs) || pass.partition(0)) return false;
        for(U stage=0;stage<4;++stage)
        {
            if(!pass.partition(pairs/2) || pass.average() || !pass.partition(pairs) || !pass.average()) return false;
            const VkBufferCopy state={0,row*stage,bytes};
            const VkBufferCopy lambda={base,row*stage+bytes,16*pairs};
            vkCmdCopyBuffer(pass.cmd,t.state.handle,t.captures.handle,1,&state);
            vkCmdCopyBuffer(pass.cmd,t.lambda.handle,t.captures.handle,1,&lambda);
            std::vector<VkBufferCopy> hinge(pairs);
            for(U j=0;j<pairs;++j) hinge[j]={base+16*(pairs+j),row*stage+bytes+16*pairs+4*j,4};
            vkCmdCopyBuffer(pass.cmd,t.lambda.handle,t.captures.handle,pairs,hinge.data());
        }
        if(!pass.finish() || *static_cast<const U*>(t.status.mapped)) return false;
        plan.complete();
        std::vector<float> ref(row);
        if(!in.read(reinterpret_cast<char*>(ref.data()),4*row)) return false;
        const float* got=static_cast<const float*>(t.captures.mapped);
        for(U j=0;j<row;++j)
        {
            ++checked;
            float d=std::fabs(got[j]-ref[j]);
            if(!std::isfinite(d)) return false;
            if(!d) continue;
            ++changed;
            peak=PxMax(peak,d);
            U w=j%(row/4);
            if(d>1.e-5f || (w<12*n && w%4==3) || (w>=12*n && (flags&1)))
            {
                if(++over<=12) std::printf("Surface shell mismatch %u stage %u word %u got %.9g expected %.9g\n",
                                          mode,j/(row/4),w,got[j],ref[j]);
            }
        }
        for(auto* b:{&t.state,&t.lambda,&t.status,&t.captures}) b->destroy(pass.device);
    }
    std::printf("Surface shell: %u words, %u differences, %u failures, max %.9g\n",checked,changed,over,peak);
    return checked==1812528 && !over && in.peek()==std::char_traits<char>::eof() && !in.bad();
}
