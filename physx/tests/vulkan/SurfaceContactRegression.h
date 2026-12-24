// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceContact.h"
#include <vector>
#include <fstream>
#include <cmath>

static bool surfaceContact(vk::Context& ctx,const std::string& path)
{
    using U=PxU32;
    vk::SurfaceContact pass(ctx);
    std::ifstream in(path.substr(0,path.find_last_of("/\\")+1)+"surface-contact-v1.ref",std::ios::binary);
    if(!in || !pass.init()) return false;
    U checked=0,changed=0,over=0,hits[2]={};
    float peak=0;
    for(U mode=0;mode<64;++mode)
    {
        U n,total;
        float dt,rest;
        if(!in.read(reinterpret_cast<char*>(&n),4) || !in.read(reinterpret_cast<char*>(&total),4) ||
           !in.read(reinterpret_cast<char*>(&dt),4) || !in.read(reinterpret_cast<char*>(&rest),4) ||
           !n || n>4100 || !total || total>3075) return false;
        const U bytes=16*n,row=2*bytes+16*total;
        struct Buffers
        {
            VkDevice device;
            vk::Buffer state,pairs,delta,status,captures;
            explicit Buffers(VkDevice d):device(d) {}
            ~Buffers()
            {
                for(auto* b:{&state,&pairs,&delta,&status,&captures}) b->destroy(device);
            }
        } t(pass.device);
        if(!t.state.create(ctx,4*bytes,true) ||
           !t.pairs.create(ctx,16*total,true) || !t.delta.create(ctx,vk::SurfaceContact::scratch(n,total),false) ||
           !t.status.create(ctx,68+8*n,true,true) || !t.captures.create(ctx,row,true)) return false;
        std::vector<float> friction(n);
        if(!in.read(static_cast<char*>(t.state.mapped),4*bytes) ||
           !in.read(reinterpret_cast<char*>(friction.data()),4*n) ||
           !in.read(static_cast<char*>(t.pairs.mapped),16*total)) return false;
        auto* table=static_cast<float*>(t.status.mapped)+17;
        for(U j=0;j<n;++j) { table[2*j]=friction[j]; table[2*j+1]=rest; }
        U* status=static_cast<U*>(t.status.mapped);
        std::memset(status,0,32);
        status[4+mode%2]=total;
        auto snap=[&](U offset,vk::Buffer& source,U size){
            const VkBufferCopy copy={0,offset,size};
            vkCmdCopyBuffer(pass.cmd,source.handle,t.captures.handle,1,&copy);
        };
        auto prepare=[&](){
            return pass.begin() && pass.prepare(pass.cmd,n,dt,t.state,t.pairs,t.delta,t.status);
        };
        for(U round=0;round<2;++round)
        {
            if(!prepare() || pass.solve() || pass.apply() || pass.count(mode%2!=0,1,total) ||
               !pass.count(mode%2!=0,0,total)) return false;
            snap(0,t.delta,bytes);
            snap(2*bytes,t.pairs,16*total);
            if(!pass.solve() || pass.solve()) return false;
            snap(bytes,t.delta,bytes);
            if(!pass.apply() || pass.apply() || !pass.finish() || status[0]) return false;
            const auto* captured=static_cast<const float*>(t.captures.mapped);
            auto compare=[&](const float* got,U size,U stage){
                std::vector<float> ref(size);
                if(!in.read(reinterpret_cast<char*>(ref.data()),4*size)) return false;
                for(U j=0;j<size;++j)
                {
                    if(!std::isfinite(ref[j]) || !std::isfinite(got[j])) return false;
                    const float diff=PxAbs(ref[j]-got[j]);
                    peak=PxMax(peak,diff);
                    changed+=diff!=0;
                    if(diff>((stage==2 && j%4==3)?0.f:1.e-5f))
                    {
                        if(over<4) std::printf("Contact mismatch %u/%u stage %u at %u: %.9g vs %.9g\n",mode,round,stage,j,got[j],ref[j]);
                        ++over;
                    }
                    ++checked;
                }
                return true;
            };
            if(!compare(captured,4*n,0)) return false;
            const auto* ids=static_cast<const U*>(t.captures.mapped)+8*n;
            for(U j=0;j<total;++j)
            {
                U flag=0;
                if(!in.read(reinterpret_cast<char*>(&flag),4) || (ids[4*j+1]>>31)!=flag)
                {
                    std::printf("Flag mismatch %u/%u pair %u: %u vs %u\n",mode,round,j,ids[4*j+1]>>31,flag);
                    return false;
                }
                hits[mode%2]+=flag;
                ++checked;
            }
            if(!compare(captured+4*n,4*n,1) || !compare(static_cast<const float*>(t.state.mapped),12*n,2)) return false;
        }
        std::vector<U> prior(16*n);
        std::memcpy(prior.data(),t.state.mapped,4*bytes);
        if(!prepare() || !pass.count(mode%2!=0,0,total-1) || !pass.solve() || !pass.apply() ||
           !pass.finish() || status[0]!=128u || std::memcmp(prior.data(),t.state.mapped,4*bytes)) return false;
        status[0]=0;
        status[4+mode%2]=1;
        static_cast<U*>(t.pairs.mapped)[0]=n;
        if(!prepare() || !pass.count(mode%2!=0,0,total) || !pass.solve() || !pass.apply() ||
           !pass.finish() || status[0]!=256u || std::memcmp(prior.data(),t.state.mapped,4*bytes)) return false;
    }
    std::printf("Surface contacts: %u words, VT %u EE %u, %u changed, %u over, max %.9g\n",
                checked,hits[0],hits[1],changed,over,peak);
    return !over && checked==2081218 && hits[0]==10332 && hits[1]==9370 && in.peek()==std::char_traits<char>::eof();
}
