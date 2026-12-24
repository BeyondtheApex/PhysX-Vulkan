// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeStress.h"
#include <fstream>
#include <cmath>
#include <vector>
#include <cstring>
static bool volumeStressCase(vk::Context& ctx,const std::string& path,bool limit)
{
    constexpr PxU32 n=513,vertices=4*n;
    std::ifstream file(path.substr(0,path.find_last_of("/\\")+1)+(limit?"volume-limit-v1.ref":"volume-stress-v1.ref"),std::ios::binary);
    const auto read=[&](void* dst,size_t bytes){return bool(file.read(static_cast<char*>(dst),bytes));};
    constexpr char header[]="PhysX-4f5f4773/VolumeStress/1";
    char tag[sizeof(header)];
    if(!read(tag,sizeof(tag)) || std::memcmp(header,tag,sizeof(tag))) return false;
    vk::VolumeStress pass(ctx);
    vk::ComputePass submit(ctx);
    if(!submit.createCommands()) return false;
    struct Buffers
    {
        VkDevice device;
        vk::Buffer input,position,result,status;
        ~Buffers(){for(auto* b:{&input,&position,&result,&status}) b->destroy(device);}
    } b={ctx.device,{},{},{},{}};
    if(!b.input.create(ctx,16*(1+5*n),true) ||
       !b.position.create(ctx,32*vertices,true) || !b.result.create(ctx,56*n,true,false,true) ||
       !b.status.create(ctx,4,true) || !read(b.input.mapped,b.input.size)) return false;
    std::memset(b.result.mapped,0,b.result.size);
    std::vector<float> ref(14*n);
    const auto* out=static_cast<const float*>(b.result.mapped);
    float peaks[3]={},rel[3]={};
    PxU32 bad[3]={};
    for(PxU32 frame=0;frame<16;++frame)
    {
        if(!read(b.position.mapped,b.position.size) || !read(ref.data(),ref.size()*4) || !submit.begin()) return false;
        std::memset(b.status.mapped,0,4);
        if(!pass.predict(submit.cmd,n,vertices,0,b.input,b.position,b.result,b.status) ||
           !pass.evaluate(vertices) || pass.evaluate(vertices) || !submit.finish() || *static_cast<PxU32*>(b.status.mapped)) return false;
        for(PxU32 i=0;i<ref.size();++i)
        {
            const PxU32 field=i<4*n?0:i<13*n?1:2;
            if(limit && field==1)
            {
                if(std::isnan(ref[i])? !std::isnan(out[i]) : (!std::isinf(ref[i]) || ref[i]!=out[i])) return false;
                continue;
            }
            float delta=std::abs(out[i]-ref[i]);
            if(!std::isfinite(delta)) return false;
            if(delta>1.e-5f && bad[field]++<3) std::printf("stress mismatch f%u field%u i%u %.9g vs %.9g\n",frame,field,i,out[i],ref[i]);
            peaks[field]=PxMax(peaks[field],delta);
            rel[field]=PxMax(rel[field],delta/PxMax(1.f,std::abs(ref[i])));
        }
    }
    for(unsigned i=0;i<3;++i) std::printf("stress field %u abs %.9g rel %.9g outside %u\n",i,peaks[i],rel[i],bad[i]);
    if(bad[0] || bad[1] || bad[2] || file.peek()!=std::char_traits<char>::eof() || file.bad()) return false;
    if(limit)
    {
        std::puts("Volume stress limit: 73872 classified CUDA tensor entries and 41040 finite components passed");
        return true;
    }
    if(!submit.begin() || pass.predict(submit.cmd,n,vertices,0,b.input,b.position,b.position,b.status) ||
       pass.predict(submit.cmd,n,vertices,0,b.input,b.position,b.result,b.result) ||
       pass.predict(submit.cmd,n+1,vertices,0,b.input,b.position,b.result,b.status) ||
       pass.predict(submit.cmd,n,vertices,vertices+1,b.input,b.position,b.result,b.status) || !submit.finish()) return false;
    for(PxU32 fault=0;fault<4;++fault)
    {
        auto* words=static_cast<PxU32*>(b.input.mapped);
        const PxU32 index=4+20*(n-1)+(fault==0?0:fault==1?4:17);
        const auto saved=words[index];
        if(fault==3) words[index-1]=0x7f7fffffu;
        words[index]=fault==0?vertices:fault==1?0x7fc00000u:fault==2?0xbf800000u:0x3effffffu;
        std::memset(b.status.mapped,0,4);
        if(!submit.begin() || !pass.predict(submit.cmd,n,vertices,0,b.input,b.position,b.result,b.status) ||
           !pass.evaluate(vertices) || !submit.finish() ||
           !(*static_cast<const PxU32*>(b.status.mapped)&(0x10000u<<fault))) return false;
        words[index]=saved;
    }
    std::puts("Volume stress: 16 CUDA frames, 114912 components and four device faults passed");
    return true;
}

static bool volumeStress(vk::Context& ctx,const std::string& path)
{
    return volumeStressCase(ctx,path,false) && volumeStressCase(ctx,path,true);
}
