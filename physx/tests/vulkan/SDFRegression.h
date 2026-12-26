// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFCases.h"
#include "SDFPacking.h"
#include "SDFTriangles.h"
#include "SDFQueueRegression.h"
#include "SDFMeshRegression.h"
#include "contact/GuContactMeshMesh.h"
#include "mesh/GuTriangleRefinement.h"
#include "foundation/PxSIMDHelpers.h"
#include <istream>
#include <cstring>
#include <cstdio>

namespace regression { namespace sdf {
struct Replay
{
    vk::SDFTriangles pass,teams;
    vk::Buffer input,pairs,output,atlas;
    explicit Replay(vk::Context& ctx,bool edit=false):pass(ctx,edit),teams(ctx,false,true) {}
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
    bool execute(Cases& data,PxU32 expected=0) { return dispatch(pass,data,expected); }
    bool dispatch(vk::SDFTriangles& kernel,Cases& data,PxU32 expected)
    {
        std::memcpy(input.mapped,data.jobs.data(),size_t(input.size));
        std::memcpy(pairs.mapped,data.pairs,size_t(pairs.size));
        std::memset(output.mapped,0xcd,size_t(output.size));
        auto* status=static_cast<PxU32*>(atlas.mapped);
        *status=0;
        if(!kernel.begin() || kernel.record(kernel.cmd,atlas,4,input,count+1,pairs,pairCount,output) ||
           kernel.record(kernel.cmd,atlas,4,input,count,pairs,pairCount,input) ||
           !kernel.record(kernel.cmd,atlas,4,input,count,pairs,pairCount,output)) return false;
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(kernel.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        if(!kernel.finish() || *status!=expected) return false;
        const auto* bytes=static_cast<const PxU8*>(output.mapped);
        for(size_t i=sizeof(vk::SdfCandidate)*count;i<output.size;i++) if(bytes[i]!=0xcd) return false;
        return true;
    }
};

// The SDK dispatches modifiable mesh pairs through Gu, even in CUDA
// scenes. Gu supplies the oracle here only, never the Vulkan simulation.
inline vk::SdfCandidate editOracle(const Gu::CollisionSDF& field,const vk::SdfPair& pair,vk::SdfTriangle t)
{
    using C=vk::SdfCandidate;
    C out={PxVec3(0),0,PxVec3(0),0};
    const auto depth=t.sub>>26;
    const PxMeshScale scale(pair.scale,pair.rotation);
    const auto inverse=scale.getInverse().toMat33();
    const PxTransform toB(pair.offset,pair.toB);
    const PxMat33Padded world(toB.q);
    const auto normals=world*inverse;
    Gu::getSubTriangle(t.a,t.b,t.c,t.sub,depth);
    const float cutoff=pair.distance/pair.scale.abs().minElement();
    if(!Gu::sdfTriangleSphericalCull(field,t.a,t.b,t.c,cutoff)) return out;
    out.flags=C::eNEAR;
    const auto diag=field.mSdfBoxUpper-field.mSdfBoxLower;
    const float limit=diag.magnitudeSquared()/256;
    if(pair.mode==1 && depth<8 && ((t.a-t.b).magnitudeSquared()>limit ||
        (t.b-t.c).magnitudeSquared()>limit || (t.c-t.a).magnitudeSquared()>limit))
    {
        out.flags|=C::eREFINE;
        return out;
    }
    PxVec3 point,dir;
    float separation=Gu::sdfTriangleCollision(field,t.a,t.b,t.c,point,dir,cutoff);
    if(separation>=cutoff) return out;
    dir=normals*dir;
    const float mag=dir.magnitudeSquared();
    if(mag<1.e-6f) return out;
    const float inv=PxRecipSqrt(mag);
    dir*=inv;
    if(pair.mode==1 && depth)
    {
        const auto n=(t.b-t.a).getNormalized().cross(t.c-t.a).getNormalized();
        const auto center=(field.mSdfBoxLower+field.mSdfBoxUpper)*0.5f;
        const auto face=(normals*n*(-PxSign((center-t.a).dot(n)))).getNormalized();
        if(!face.isZero()) { dir=face; dir/=inv; dir*=inv; }
    }
    out.flags|=C::eHIT;
    out.point=toB.p+(world*scale.toMat33())*point;
    out.normal=pair.mode>=2 ? dir : -dir;
    out.separation=separation*inv;
    return out;
}

inline bool editTriangles(vk::Context& ctx)
{
    Replay replay(ctx,true);
    if(!replay.init()) return false;
    unsigned hits=0,refined=0,errors=0;
    float point=0,normal=0,depth=0;
    for(unsigned mode=0;mode<16;mode++)
    {
        bool skew=(mode&4)!=0;
        if(mode%4==0 && !replay.load(skew)) return false;
        Cases cases(mode%4);
        if(mode<8)
        {
            for(auto& p:cases.pairs)
            {
                p.rotation=PxQuat(PxIdentity);
                p.scale=p.manager<3 ? PxVec3(1) : PxVec3(2.f,0.5f,1.f);
                p.toB=PxQuat(PxIdentity);
            }
        }
        cases.pairs[5].mode=vk::SdfPair::eREVERSE_LOCAL;
        // The root pass supplies field-space triangles. Preserve the old
        // inputs in the first sweep, then add rotated nonuniform transforms.
        for(auto& job:cases.jobs)
        {
            const auto& p=cases.pairs[job.pair];
            const auto inverse=PxMeshScale(p.scale,p.rotation).getInverse().toMat33();
            for(auto* v:{&job.a,&job.b,&job.c})
                *v=inverse*(p.mode==3 ? PxTransform(p.offset,p.toB).transformInv(*v) : *v);
        }
        auto* mesh=static_cast<Gu::TriangleMesh*>(scenesdf::cook(mode%4,skew,*PxGetStandaloneInsertionCallback()));
        if(!mesh) return false;
        const Gu::CollisionSDF field(mesh->getSdfDataFast());
        if(!replay.execute(cases)) { mesh->release(); return false; }
        const auto* results=static_cast<const vk::SdfCandidate*>(replay.output.mapped);
        for(unsigned j=0;j<count;j++)
        {
            const auto& t=cases.jobs[j];
            const auto a=editOracle(field,cases.pairs[t.pair],t);
            const auto& b=results[j];
            const float p=(a.point-b.point).abs().maxElement(),n=(a.normal-b.normal).abs().maxElement();
            const float d=PxAbs(a.separation-b.separation);
            if(a.flags!=b.flags || !b.point.isFinite() || !b.normal.isFinite() ||
               !PxIsFinite(b.separation) || p>2.e-6f || n>2.e-6f || d>2.e-6f)
            {
                if(++errors<=8) std::fprintf(stderr,"Edit SDF %u/%u flags %u/%u point %.8g normal %.8g depth %.8g\n",
                                             mode,j,a.flags,b.flags,p,n,d);
            }
            point=PxMax(point,p);
            normal=PxMax(normal,n);
            depth=PxMax(depth,d);
            hits+=!!(a.flags&vk::SdfCandidate::eHIT);
            refined+=!!(a.flags&vk::SdfCandidate::eREFINE);
        }
        mesh->release();
    }
    std::printf("Edit SDF: %u triangles, %u hits, %u refinements, max %.8g %.8g %.8g, %u errors\n",
                count*16,hits,refined,point,normal,depth,errors);
    return hits && refined && !errors;
}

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
    if(!editTriangles(ctx)) return false;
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
        // Reuse exactly the same cooked atlas for the two execution
        // layouts. The device queue may switch at any subdivision depth.
        if(!replay.teams.init() || !replay.dispatch(replay.teams,cases,0)) return false;
        std::vector<vk::SdfCandidate> parallel(count);
        std::memcpy(parallel.data(),replay.output.mapped,count*sizeof(parallel[0]));
        if(!replay.execute(cases)) return false;
        auto* actual=static_cast<const vk::SdfCandidate*>(replay.output.mapped);
        for(unsigned j=0;j<count;++j)
        {
            const auto& a=expected[j];
            const auto& b=actual[j];
            const auto& c=parallel[j];
            if(b.flags!=c.flags || b.point!=c.point || b.normal!=c.normal || b.separation!=c.separation)
            {
                std::fprintf(stderr,"SDF team mismatch mode %u triangle %u flags %u/%u\n",mode,j,b.flags,c.flags);
                return false;
            }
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
    if(!replay.execute(fault,3) || !replay.dispatch(replay.teams,fault,3)) return false;
    Cases retry(3);
    if(!replay.dispatch(replay.teams,retry,0) || !replay.execute(retry)) return false;
    std::printf("SDF teams: %u matched candidates and fault recovery\n",count*8);
    const auto* recovered=static_cast<const vk::SdfCandidate*>(replay.output.mapped);
    for(unsigned j=0;j<count;++j) if(recovered[j].flags!=expected[j].flags) return false;
    std::printf("SDF triangles: %u inputs, %u near, %u hits, %u refinements, levels %x, "
                "max position %.9g normal %.9g separation %.9g\n",
                count*8,nearCount,hits,refine,levels,maxPoint,maxNormal,maxSep);
    return nearCount<count*8 && nearCount>hits && hits>0 && refine>0 && levels==0x1ff;
}
} }
