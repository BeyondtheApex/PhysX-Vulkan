// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceMotion.h"
#include <vector>
#include <fstream>
#include <cmath>
#include <cstring>

static bool surfaceMotion(vk::Context& ctx,const std::string& path)
{
    using U=PxU32;
    struct Test
    {
        vk::SurfaceMotion pass;
        vk::Buffer staging,state,status,captures;
        explicit Test(vk::Context& c):pass(c) {}
        ~Test()
        {
            for(auto* b:{&staging,&state,&status,&captures}) b->destroy(pass.device);
        }
    } t(ctx);
    auto& pass=t.pass;
    std::ifstream in(path.substr(0,path.find_last_of("/\\")+1)+"surface-motion-v1.ref",std::ios::binary);
    if(!in || !pass.init()) return false;
    U frames=0,checked=0,changed=0,over=0;
    float peak=0;
    for(U mode=0;mode<160;++mode)
    {
        vk::SurfaceTime p;
        if(!in.read(reinterpret_cast<char*>(&p),sizeof(p)) || !p.n || p.n>2051 || p.steps>5) return false;
        const U bytes=80*p.n,row=bytes+32,count=2+2*p.steps;
        if(!t.staging.create(ctx,row,true) || !t.state.create(ctx,bytes,false) ||
           !t.status.create(ctx,32,false) || !t.captures.create(ctx,row*count,true)) return false;
        if(!in.read(static_cast<char*>(t.staging.mapped),row) || !pass.begin()) return false;
        auto copy=[&](vk::Buffer& from,U first,vk::Buffer& to,U dest,U length){
            const VkBufferCopy region={first,dest,length};
            vkCmdCopyBuffer(pass.cmd,from.handle,to.handle,1,&region);
        };
        copy(t.staging,0,t.status,0,32);
        copy(t.staging,32,t.state,0,bytes);
        U cursor=0;
        auto snap=[&](){
            copy(t.status,0,t.captures,cursor,32);
            copy(t.state,0,t.captures,cursor+32,bytes);
            cursor+=row;
        };
        auto small=t.state;
        --small.size;
        if(pass.prepare(pass.cmd,p,small,t.status) || pass.prepare(pass.cmd,p,t.state,t.state) ||
           !pass.prepare(pass.cmd,p,t.state,t.status) || pass.updateHistory() || (p.steps && pass.finalize())) return false;
        snap();
        for(U step=0;step<p.steps;++step)
        {
            if(!pass.advance(!(p.flags&vk::SurfaceTime::Adaptive) && step%2==0) ||
               pass.advance(false) || pass.finalize()) return false;
            snap();
            if(!pass.updateHistory()) return false;
            snap();
        }
        if(pass.advance(true) || !pass.finalize() || pass.finalize()) return false;
        snap();
        if(cursor!=row*count || !pass.finish()) return false;
        std::vector<U> ref(row/4);
        for(U stage=0;stage<count;++stage)
        {
            if(!in.read(reinterpret_cast<char*>(ref.data()),row)) return false;
            const auto* result=static_cast<const U*>(t.captures.mapped)+stage*(row/4);
            for(U j=0;j<row/4;++j)
            {
                ++checked;
                const bool exact=(j<8 && j!=2 && j!=6) || j%4==3;
                float a,b;
                std::memcpy(&a,result+j,4);
                std::memcpy(&b,&ref[j],4);
                if(!exact && (!std::isfinite(a) || !std::isfinite(b))) return false;
                if(result[j]==ref[j]) continue;
                ++changed;
                const float d=std::fabs(a-b);
                peak=PxMax(d,peak);
                if(exact || d>1.e-5f)
                {
                    if(++over<=12) std::printf("Surface mismatch %u stage %u word %u got %.9g expected %.9g\n",mode,stage,j,a,b);
                }
            }
            ++frames;
        }
        if(mode<3)
        {
            // A bad inverse mass, a NaN velocity or an invalid wake
            // counter must poison the candidate even on fixed vertices.
            auto* raw=static_cast<U*>(t.staging.mapped);
            if(mode==0) raw[8+3]=0xbf800000;
            if(mode==1) raw[8+4*p.n]=0x7fc00000;
            if(mode==2) raw[6]=0xbf800000;
            if(!pass.begin()) return false;
            copy(t.staging,0,t.status,0,32);
            copy(t.staging,32,t.state,0,bytes);
            if(!pass.prepare(pass.cmd,p,t.state,t.status)) return false;
            for(U j=0;j<p.steps;++j) if(!pass.advance(false) || !pass.updateHistory()) return false;
            if(!pass.finalize()) return false;
            copy(t.status,0,t.captures,0,32);
            if(!pass.finish() || !(*static_cast<const U*>(t.captures.mapped)&(mode==2?32u:1u))) return false;
        }
        for(auto* b:{&t.staging,&t.state,&t.status,&t.captures}) b->destroy(pass.device);
    }
    if(in.peek()!=std::char_traits<char>::eof() || in.bad() || checked!=10710880 || frames!=1040) return false;
    std::printf("Surface motion: %u CUDA stages, %u words, %u bit differences, %u failures, max %.9g\n",frames,checked,changed,over,peak);
    return over==0;
}
