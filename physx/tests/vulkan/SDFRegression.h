// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFCases.h"
#include "SDFPacking.h"
#include "SDFTriangles.h"
#include "SDFQueueRegression.h"
#include "SDFMeshRegression.h"
#include <istream>
#include <cstring>
#include <cstdio>

namespace regression { namespace sdf {
struct Replay
{
    vk::SDFTriangles pass;
    vk::Buffer input,pairs,output,atlas;
    explicit Replay(vk::Context& ctx):pass(ctx) {}
    ~Replay()
    {
        input.destroy(pass.device);
        pairs.destroy(pass.device);
        output.destroy(pass.device);
        atlas.destroy(pass.device);
    }
    bool init()
    {
        return pass.init() && input.create(pass.ctx,sizeof(vk::SdfTriangle)*count,true) &&
               pairs.create(pass.ctx,sizeof(vk::SdfPair)*pairCount,true) &&
               output.create(pass.ctx,sizeof(vk::SdfCandidate)*(count+1),true);
    }
    bool load(bool skew)
    {
        std::vector<PxU32> words(5,0);
        for(unsigned i=0;i<4;i++)
        {
            auto* cooked=static_cast<Gu::TriangleMesh*>(scenesdf::cook(i,skew,*PxGetStandaloneInsertionCallback()));
            if(!cooked) return false;
            const auto& s=cooked->getSdfDataFast();
            const bool ok=vk::sdf::valid(s);
            if(ok)
            {
                const auto base=PxU32(words.size());
                words[1+i]=base;
                words.resize(base+vk::sdf::words(s));
                vk::sdf::pack(words.data(),base,s);
            }
            cooked->release();
            if(!ok) return false;
        }
        atlas.destroy(pass.device);
        if(!atlas.create(pass.ctx,words.size()*4,true)) return false;
        std::memcpy(atlas.mapped,words.data(),words.size()*4);
        return true;
    }
    bool execute(Cases& data,PxU32 expected=0)
    {
        std::memcpy(input.mapped,data.jobs.data(),size_t(input.size));
        std::memcpy(pairs.mapped,data.pairs,size_t(pairs.size));
        std::memset(output.mapped,0xcd,size_t(output.size));
        auto* status=static_cast<PxU32*>(atlas.mapped);
        *status=0;
        if(!pass.begin() || pass.record(pass.cmd,atlas,4,input,count+1,pairs,pairCount,output) ||
           pass.record(pass.cmd,atlas,4,input,count,pairs,pairCount,input) ||
           !pass.record(pass.cmd,atlas,4,input,count,pairs,pairCount,output)) return false;
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        if(!pass.finish() || *status!=expected) return false;
        const auto* bytes=static_cast<const PxU8*>(output.mapped);
        for(size_t i=sizeof(vk::SdfCandidate)*count;i<output.size;i++) if(bytes[i]!=0xcd) return false;
        return true;
    }
};

// Reflection in the target's scale axes is an isometry. Reflecting both
// the target and the scaled triangle preserves the vertex-space query.
// Test all sign masks plus central inversion with rotated scale axes.
inline bool reflections(Replay& replay,unsigned slot)
{
    Cases base(slot);
    base.pairs[5].mode=vk::SdfPair::eREVERSE_LOCAL;
    std::vector<vk::SdfCandidate> original(count);
    for(unsigned mask=8;mask;--mask)
    {
        if(mask==7)
            for(auto& p:base.pairs)
            {
                p.rotation=PxQuat(PxIdentity);
                p.toB=PxQuat(PxIdentity);
            }
        if(mask>=7)
        {
            if(!replay.execute(base)) return false;
            std::memcpy(original.data(),replay.output.mapped,count*sizeof(original[0]));
        }
        const unsigned bits=mask==8 ? 7 : mask;
        const PxVec3 sign(bits&1 ? -1.f : 1.f,bits&2 ? -1.f : 1.f,bits&4 ? -1.f : 1.f);
        Cases reflected=base;
        for(auto& p:reflected.pairs)
        {
            p.scale=p.scale.multiply(sign);
            p.offset=p.offset.multiply(sign);
        }
        for(auto& t:reflected.jobs)
        {
            t.a=t.a.multiply(sign);
            t.b=t.b.multiply(sign);
            t.c=t.c.multiply(sign);
        }
        if(!replay.execute(reflected)) return false;
        const auto* result=static_cast<const vk::SdfCandidate*>(replay.output.mapped);
        for(unsigned i=0;i<count;i++)
        {
            const auto& a=original[i];
            const auto& b=result[i];
            if(a.flags!=b.flags || a.separation!=b.separation ||
               a.point.multiply(sign)!=b.point || a.normal.multiply(sign)!=b.normal)
            {
                std::fprintf(stderr,"SDF reflection slot %u mask %u triangle %u flags %u/%u\n",
                             slot,mask,i,a.flags,b.flags);
                return false;
            }
        }
    }
    return true;
}

inline bool run(vk::Context& ctx,std::istream& ref,SolverCheck solve)
{
    Replay replay(ctx);
    if(!replay.init()) return false;
    std::vector<vk::SdfCandidate> expected(count);
    float maxPoint=0,maxNormal=0,maxSep=0;
    unsigned nearCount=0,hits=0,refine=0,levels=0;
    for(unsigned mode=0;mode<8;++mode)
    {
        if(mode%4==0 && !replay.load(mode>=4)) return false;
        if(!reflections(replay,mode%4)) return false;
        Cases cases(mode%4);
        if(!ref.read(reinterpret_cast<char*>(expected.data()),count*sizeof(expected[0]))) return false;
        if(!replay.execute(cases)) return false;
        auto* actual=static_cast<const vk::SdfCandidate*>(replay.output.mapped);
        for(unsigned j=0;j<count;++j)
        {
            const auto& a=expected[j];
            const auto& b=actual[j];
            const float point=(a.point-b.point).abs().maxElement();
            const float normal=(a.normal-b.normal).abs().maxElement();
            const float sep=PxAbs(a.separation-b.separation);
            if(a.flags!=b.flags || a.flags>7 || !a.point.isFinite() || !b.point.isFinite() ||
               !a.normal.isFinite() || !b.normal.isFinite() || !PxIsFinite(sep) ||
               point>0x1p-20f || normal>0x1p-20f || sep>0x1p-23f)
            {
                std::fprintf(stderr,"SDF triangle %u/%u: flags %u vs %u, position %.9g normal %.9g separation %.9g\n",
                             mode,j,a.flags,b.flags,point,normal,sep);
                return false;
            }
            if(a.flags&vk::SdfCandidate::eNEAR) ++nearCount;
            if(a.flags&vk::SdfCandidate::eHIT)
            {
                ++hits;
                levels|=1u<<(cases.jobs[j].sub>>26);
                if(b.separation>=cases.pairs[cases.jobs[j].pair].distance) return false;
            }
            if(a.flags&vk::SdfCandidate::eREFINE) ++refine;
            maxPoint=PxMax(maxPoint,point);
            maxNormal=PxMax(maxNormal,normal);
            maxSep=PxMax(maxSep,sep);
        }
        TreeTest tree(ctx);
        if(!tree.run(ref,replay.atlas,replay.input,replay.pairs,mode)) return false;
    }
    MeshReplay meshes(ctx);
    if(!meshes.initialize() || !meshes.run(ref,0,solve) || !meshes.run(ref,1,solve) ||
       !meshes.overlapTest(ref,false) || !meshes.overlapTest(ref,true)) return false;
    for(unsigned i=0;i<2;++i)
    {
        PatchReplay patches(ctx);
        if(!patches.stress(ref,i!=0)) return false;
    }
    {
        PatchReplay patches(ctx);
        if(!patches.reports(ref,solve)) return false;
    }
    Cases fault(0);
    std::printf("SDF mirrored scales: %u exact reflected candidates\n",count*8*8);
    fault.jobs[1].pair=pairCount;
    fault.jobs[2].sub=9u<<26;
    fault.pairs[3].slot=4;
    fault.pairs[4].scale.x=0;
    if(!replay.execute(fault,3)) return false;
    Cases retry(3);
    if(!replay.execute(retry)) return false;
    const auto* recovered=static_cast<const vk::SdfCandidate*>(replay.output.mapped);
    for(unsigned j=0;j<count;++j) if(recovered[j].flags!=expected[j].flags) return false;
    std::printf("SDF triangles: %u inputs, %u near, %u hits, %u refinements, levels %x, "
                "max position %.9g normal %.9g separation %.9g\n",
                count*8,nearCount,hits,refine,levels,maxPoint,maxNormal,maxSep);
    return nearCount<count*8 && nearCount>hits && hits>0 && refine>0 && levels==0x1ff;
}
} }
