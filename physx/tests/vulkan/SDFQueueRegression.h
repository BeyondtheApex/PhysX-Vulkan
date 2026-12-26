// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFQueue.h"
#include "SDFCases.h"
#include <istream>
#include <cstdio>
#include <cstring>

namespace regression { namespace sdf {
struct TreeTest
{
    using Status=vk::SdfQueueStatus;
    vk::SDFQueue pass;
    vk::Buffer readback;
    std::vector<vk::SdfHit> expected;
    unsigned levels[9][4]={};
    unsigned peak=0,total=0;
    explicit TreeTest(vk::Context& ctx) : pass(ctx) {}
    ~TreeTest() { readback.destroy(pass.device); }

    bool load(std::istream& ref)
    {
        for(auto& row:levels)
        {
            if(!ref.read(reinterpret_cast<char*>(row),sizeof(row)) ||
               row[0]>1000000 || row[1]>row[0] || row[2]>row[1] || row[3]>4*row[1]) return false;
            peak=PxMax(peak,row[0]);
            total+=row[0];
            if(row[2])
            {
                const size_t first=expected.size();
                expected.resize(first+row[2]);
                if(!ref.read(reinterpret_cast<char*>(expected.data()+first),sizeof(vk::SdfHit)*row[2])) return false;
            }
        }
        return !expected.empty() && readback.create(pass.ctx,sizeof(Status)+sizeof(vk::SdfHit)*(expected.size()+1),true);
    }

    bool submit(vk::Buffer& atlas,const vk::Buffer& input,const vk::Buffer& pairs,unsigned n,Status& status)
    {
        *static_cast<PxU32*>(atlas.mapped)=0;
        if(!pass.begin()) return false;
        const auto& hits=pass.contacts();
        auto cmd=pass.cmd;
        vkCmdFillBuffer(cmd,hits.handle,0,hits.size,0xcdcdcdcdu);
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|
                             VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&b,0,nullptr,0,nullptr);
        if(!pass.record(cmd,atlas,4,input,n,pairs,pairCount)) return false;
        VkBufferCopy copy={0,0,sizeof(Status)};
        vkCmdCopyBuffer(cmd,pass.statusBuffer().handle,readback.handle,1,&copy);
        copy.dstOffset=sizeof(Status);
        copy.size=hits.size;
        if(copy.size>readback.size-copy.dstOffset) return false;
        vkCmdCopyBuffer(cmd,hits.handle,readback.handle,1,&copy);
        b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
        if(!pass.finish()) return false;
        std::memcpy(&status,readback.mapped,sizeof(status));
        const auto* data=static_cast<const PxU8*>(readback.mapped)+sizeof(Status);
        for(size_t i=expected.size()*sizeof(vk::SdfHit);i<hits.size;++i) if(data[i]!=0xcd) return false;
        return true;
    }

    bool check(const Status& status,unsigned mode)
    {
        if(status.error || status.published!=expected.size() || status.requiredHits!=expected.size() ||
           status.requiredWork!=peak)
        {
            std::fprintf(stderr,"SDF queue %u: error %u, published %u/%zu, work %u/%u, hits %u\n",
                         mode,status.error,status.published,expected.size(),status.requiredWork,peak,status.requiredHits);
            return false;
        }
        unsigned first=0;
        for(unsigned d=0;d<9;++d)
        {
            const auto& l=status.levels[d];
            const auto& row=levels[d];
            const unsigned groups=(row[0]+127)/128;
            if(l.count!=row[0] || l.nearCount!=row[1] || l.hits!=row[2] || l.children!=row[3] ||
               l.firstHit!=first || l.groupsX*l.groupsY!=groups || l.groupsZ!=1 ||
               l.tilesX!=(groups+127)/128 || l.tilesY!=1 || l.tilesZ!=1)
            {
                std::fprintf(stderr,"SDF queue %u depth %u: got %u/%u/%u/%u, wanted %u/%u/%u/%u\n",
                             mode,d,l.count,l.nearCount,l.hits,l.children,row[0],row[1],row[2],row[3]);
                return false;
            }
            first+=row[2];
        }
        const auto* actual=reinterpret_cast<const vk::SdfHit*>(static_cast<const PxU8*>(readback.mapped)+sizeof(Status));
        float maxPoint=0,maxNormal=0,maxSep=0;
        for(size_t i=0;i<expected.size();++i)
        {
            const auto& a=expected[i];
            const auto& b=actual[i];
            const float point=(a.contact.point-b.contact.point).abs().maxElement();
            const float normal=(a.contact.normal-b.contact.normal).abs().maxElement();
            const float sep=PxAbs(a.contact.separation-b.contact.separation);
            if(a.root!=b.root || a.sub!=b.sub || a.face!=b.face || a.pair!=b.pair ||
               a.contact.flags!=b.contact.flags || !a.contact.point.isFinite() || !b.contact.point.isFinite() ||
               !a.contact.normal.isFinite() || !b.contact.normal.isFinite() || !PxIsFinite(sep) ||
               point>0x1p-20f || normal>0x1p-20f || sep>0x1p-23f)
            {
                std::fprintf(stderr,"SDF tree %u hit %zu: roots %u/%u paths %x/%x, point %.9g normal %.9g sep %.9g\n",
                             mode,i,a.root,b.root,a.sub,b.sub,point,normal,sep);
                return false;
            }
            maxPoint=PxMax(maxPoint,point);
            maxNormal=PxMax(maxNormal,normal);
            maxSep=PxMax(maxSep,sep);
        }
        std::printf("SDF tree %u: %u jobs, %u hits, peak %u, max point %.9g normal %.9g sep %.9g\n",
                    mode,total,first,peak,maxPoint,maxNormal,maxSep);
        return true;
    }

    bool largeScan(vk::Buffer& atlas,const vk::Buffer& pairs,const vk::SdfTriangle& seed)
    {
        // Carry across 128 tiles, with a nonempty partial block after it.
        constexpr unsigned boundary=128*128*128,large=boundary+131;
        constexpr unsigned keep[]={0,127,128,16383,16384,boundary-1,boundary,large-1};
        constexpr unsigned k=sizeof(keep)/sizeof(keep[0]);
        vk::Buffer input;
        if(!pass.reserve(large,k) || !input.create(pass.ctx,large*sizeof(seed),true))
        {
            input.destroy(pass.device);
            return false;
        }
        auto* data=static_cast<vk::SdfTriangle*>(input.mapped);
        for(unsigned i=0;i<large;++i)
            data[i]={PxVec3(10,0,0),i,PxVec3(10,1,0),0,PxVec3(10,0,1),0};
        for(auto j:keep) { data[j]=seed; data[j].face=j; }
        Status s={};
        // Exercise both sides of the four-group crossover. The first
        // three marked roots are already present. A fourth is always
        // placed at the active tail, then removed before the next run.
        for(unsigned n=511;n<=513;n++)
        {
            const auto saved=data[n-1];
            data[n-1]=seed;
            data[n-1].face=n-1;
            const bool done=submit(atlas,input,pairs,n,s);
            data[n-1]=saved;
            const auto* hits=reinterpret_cast<const vk::SdfHit*>(static_cast<const PxU8*>(readback.mapped)+sizeof(Status));
            if(!done || s.error || s.published!=4 || s.requiredHits!=4 || s.requiredWork!=n ||
               s.levels[0].nearCount!=4 || s.levels[0].hits!=4 || s.levels[0].children ||
               hits[0].root!=0 || hits[1].root!=127 || hits[2].root!=128 ||
               hits[3].root!=n-1 || hits[3].face!=n-1 || !(hits[3].contact.flags&vk::SdfCandidate::eHIT))
            {
                std::fprintf(stderr,"SDF queue crossover failed at %u jobs\n",n);
                input.destroy(pass.device);
                return false;
            }
        }
        const bool ok=submit(atlas,input,pairs,large,s);
        input.destroy(pass.device);
        if(!ok || s.error || s.published!=k || s.requiredWork!=large || s.requiredHits!=k ||
           s.levels[0].nearCount!=k || s.levels[0].tilesX!=129 || s.levels[0].children) return false;
        const auto* actual=reinterpret_cast<const vk::SdfHit*>(static_cast<const PxU8*>(readback.mapped)+sizeof(Status));
        for(unsigned i=0;i<k;++i)
            if(actual[i].root!=keep[i] || actual[i].face!=keep[i] || actual[i].pair!=seed.pair ||
               actual[i].sub || !(actual[i].contact.flags&vk::SdfCandidate::eHIT)) return false;
        std::printf("SDF tile carry: %u tasks, %u ordered hits\n",large,k);
        return true;
    }

    bool run(std::istream& ref,vk::Buffer& atlas,vk::Buffer& input,vk::Buffer& pairs,unsigned mode)
    {
        if(!load(ref)) return false;
        Cases cases(mode%4);
        queueCases(cases,mode);
        const unsigned n=unsigned(cases.jobs.size()),hits=unsigned(expected.size());
        if(n!=levels[0][0] || n*sizeof(vk::SdfTriangle)>input.size) return false;
        std::memcpy(input.mapped,cases.jobs.data(),n*sizeof(vk::SdfTriangle));
        std::memcpy(pairs.mapped,cases.pairs,sizeof(cases.pairs));
        Status status={};
        auto execute=[&]() { return submit(atlas,input,pairs,n,status); };
        if(mode==0)
        {
            if(!pass.reserve(n,0) || levels[8][2]==0 || levels[0][3]<=1024 || peak<=128*128 ||
               pass.reserve(PX_MAX_U32,hits) || pass.reserve(peak,PX_MAX_U32) ||
               !submit(atlas,input,pairs,0,status) || status.error || status.published || status.requiredWork) return false;
            if(!pass.reserve(n-1,0) || !execute() || status.error!=Status::eWORK_OVERFLOW ||
               status.requiredWork!=n || status.published || !pass.grow(status)) return false;
            if(!execute() || status.error!=(Status::eWORK_OVERFLOW|Status::eHIT_OVERFLOW) ||
               status.requiredWork!=levels[0][3] || status.requiredHits!=levels[0][2] || status.published) return false;
            unsigned retries=0;
            while(status.error)
            {
                if(++retries>4 || !pass.grow(status) || !execute()) return false;
            }
            if(!check(status,mode)) return false;
            std::printf("SDF growth: %u retries from %u tasks and zero contacts\n",retries,n);
            if(!pass.reserve(peak-1,hits) || !execute() || status.error!=Status::eWORK_OVERFLOW ||
               status.requiredWork!=peak || status.published || !pass.grow(status)) return false;
            if(!pass.reserve(peak,0) || !execute() || status.error!=Status::eHIT_OVERFLOW ||
               status.requiredHits!=hits || status.published || status.levels[8].hits!=levels[8][2]) return false;
            if(!pass.reserve(peak,hits-1) || !execute() || status.error!=Status::eHIT_OVERFLOW ||
               status.requiredHits!=hits || status.published || !pass.grow(status)) return false;
            auto* data=static_cast<vk::SdfTriangle*>(input.mapped);
            data[n-1].pair=pairCount;
            if(!execute() || status.error!=1 || status.published || pass.grow(status)) return false;
            data[n-1]=cases.jobs.back();
        }
        // Reserve a physical guard record, then enforce the exact logical limit.
        if(!pass.reserve(peak,hits+1) || !pass.reserve(peak,hits)) return false;
        if(!execute() || !check(status,mode)) return false;
        std::vector<PxU8> saved(size_t(readback.size));
        std::memcpy(saved.data(),readback.mapped,saved.size());
        if(!execute() || std::memcmp(saved.data(),readback.mapped,saved.size())!=0) return false;
        return mode!=0 || largeScan(atlas,pairs,cases.jobs[0]);
    }
};
} }
