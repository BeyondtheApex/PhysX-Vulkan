// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFMeshCases.h"
#include "SDFMeshes.h"
#include "SDFPacking.h"
#include "SDFQueueRegression.h"

namespace regression { namespace sdf {
struct MeshReplay : MeshCases
{
    vk::Context& ctx;
    vk::SceneMeshes geometry;
    vk::SceneShapeCache cache;
    vk::SDFMeshes builder;
    vk::Buffer atlas,assembled;
    PxTriangleMesh* extra=nullptr;
    explicit MeshReplay(vk::Context& c):ctx(c),geometry(c),builder(c) {}
    ~MeshReplay()
    {
        if(extra) extra->release();
        cache.destroy(ctx.device);
        atlas.destroy(ctx.device);
        assembled.destroy(ctx.device);
    }
    bool initialize()
    {
        if(!cook()) return false;
        extra=scenesdf::cook(0,true,*PxGetStandaloneInsertionCallback());
        if(!extra) return false;
        std::vector<PxU32> words(1+slots,0);
        for(unsigned i=0;i<slots;++i)
        {
            const auto& s=mesh[i]->getSdfDataFast();
            if(!vk::sdf::valid(s)) return false;
            const auto base=PxU32(words.size());
            words[1+i]=base;
            words.resize(base+vk::sdf::words(s));
            vk::sdf::pack(words.data(),base,s);
        }
        const auto size=slots*sizeof(vk::RigidShapeResult);
        if(!atlas.create(ctx,words.size()*4,true) || !cache.host.create(ctx,size,true) ||
           !cache.gpu.create(ctx,size,false) || !cache.indices.resize(100,PX_MAX_U32)) return false;
        std::memcpy(atlas.mapped,words.data(),words.size()*4);
        frame(0);
        for(unsigned i=0;i<slots;++i)
        {
            const auto& s=shapes[i];
            auto& output=static_cast<vk::RigidShapeResult*>(cache.host.mapped)[i];
            output={};
            std::memcpy(&output.rotation,&s.pose.q,sizeof(PxQuat));
            std::memcpy(output.position,&s.pose.p,sizeof(PxVec3));
            cache.active.pushBack(s.id);
            cache.indices[s.id]=i;
        }
        cache.published=true;
        return true;
    }
    bool prepare(unsigned step)
    {
        if(!builder.begin(managers)) return false;
        for(auto& l:links)
        {
            const Instance& a=shapes[l.x];
            const Instance& b=shapes[l.y];
            PxTriangleMeshGeometry x(mesh[l.x],a.scale),y(mesh[l.y],b.scale);
            if(!builder.add(geometry,cache,{x,a.pose,a.margin,a.id,l.x,a.material},
                            {y,b.pose,b.margin,b.id,l.y,b.material},l.id,l.seed)) return false;
        }
        return builder.residentCount()==slots-step && builder.managerCount()==managers;
    }
    bool run(std::istream& ref,unsigned step)
    {
        frame(step);
        geometry.begin();
        if(!step && !geometry.collect(extra)) return false;
        for(auto* m:mesh) if(!geometry.collect(m)) return false;
        if(!geometry.prepare() || !prepare(step) ||
           (step && (!geometry.migrationBytes() || geometry.uploadBytes()))) return false;
        const unsigned n=builder.pairCount(),k=builder.rootCount();
        unsigned counts[3];
        std::vector<vk::SdfPair> pairs(n);
        std::vector<vk::SdfTriangle> roots(k);
        vk::SdfFrame frames[managers];
        const auto bytes=sizeof(roots[0])*k;
        TreeTest tree(ctx);
        if(!ref.read(reinterpret_cast<char*>(counts),sizeof(counts)) || counts[0]!=n || counts[1]!=k ||
           counts[2]!=managers || !ref.read(reinterpret_cast<char*>(pairs.data()),n*sizeof(pairs[0])) ||
           !ref.read(reinterpret_cast<char*>(frames),sizeof(frames)) ||
           !ref.read(reinterpret_cast<char*>(roots.data()),bytes) || !tree.load(ref)) return false;
        auto& pass=tree.pass;
        if(!assembled.handle && !assembled.create(ctx,builder.pairBytes()+bytes,true)) return false;
        if(assembled.size<builder.pairBytes()+bytes || !pass.reserve(tree.peak,unsigned(tree.expected.size())+1) ||
           !pass.begin()) return false;
        auto cmd=pass.cmd;
        if(!step)
        {
            VkBufferCopy cp={0,0,cache.host.size};
            vkCmdCopyBuffer(cmd,cache.host.handle,cache.gpu.handle,1,&cp);
        }
        if(builder.record(cmd,geometry,cache,atlas,slots) || !geometry.record(cmd)) return false;
        auto submit=[&](bool fault,bool reuse=false) {
            if(builder.record(cmd,geometry,cache,geometry.buffer(),slots) ||
               (!reuse && !builder.record(cmd,geometry,cache,atlas,slots)) ||
               builder.traverse(cmd,pass,atlas,slots-1) ||
               !builder.traverse(cmd,pass,atlas,slots)) return false;
            VkBufferCopy cp={0,0,sizeof(vk::SdfQueueStatus)};
            vkCmdCopyBuffer(cmd,pass.statusBuffer().handle,tree.readback.handle,1,&cp);
            if(!fault)
            {
                cp={0,sizeof(vk::SdfQueueStatus),pass.contacts().size};
                vkCmdCopyBuffer(cmd,pass.contacts().handle,tree.readback.handle,1,&cp);
                cp={0,0,builder.pairBytes()};
                vkCmdCopyBuffer(cmd,builder.pairBuffer().handle,assembled.handle,1,&cp);
                cp={0,builder.pairBytes(),bytes};
                vkCmdCopyBuffer(cmd,builder.rootBuffer().handle,assembled.handle,1,&cp);
            }
            VkMemoryBarrier b={};
            b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
            b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
            return pass.finish();
        };
        const auto& status=*static_cast<const vk::SdfQueueStatus*>(tree.readback.mapped);
        if(!step)
        {
            auto* words=static_cast<unsigned*>(atlas.mapped);
            const unsigned saved=words[1];
            words[1]=0;
            if(!submit(true) || status.error!=vk::SdfQueueStatus::eINVALID_PAIR || status.published || status.levels[0].count ||
               pass.grow(status)) return false;
            words[1]=saved;
            words[0]=0;
            if(!prepare(step) || !pass.begin()) return false;
            cmd=pass.cmd;
        }
        if(step)
        {
            // Drop one contact slot, then retry with the assembled roots still
            // resident. No geometry upload, pose gather or root rebuild.
            if(!pass.reserve(tree.peak,unsigned(tree.expected.size())-1) || !submit(true) ||
               status.error!=vk::SdfQueueStatus::eHIT_OVERFLOW || status.published ||
               status.requiredHits!=tree.expected.size() ||
               !pass.reserve(tree.peak,status.requiredHits) || !pass.begin()) return false;
            cmd=pass.cmd;
        }
        if(!submit(false,step!=0) || !geometry.publish()) return false;
        const auto* data=static_cast<const PxU8*>(assembled.mapped);
        if(std::memcmp(data+builder.frameOffset(),frames,sizeof(frames))) return false;
        const auto* actual=reinterpret_cast<const vk::SdfPair*>(data);
        const auto* output=reinterpret_cast<const vk::SdfTriangle*>(data+builder.pairBytes());
        float maxError=0;
        for(unsigned i=0;i<n;++i)
        {
            const auto& a=pairs[i];
            const auto& b=actual[i];
            float e=PxMax((a.offset-b.offset).abs().maxElement(),(a.toB-b.toB).magnitude());
            if(!PxIsFinite(e) || e>0x1p-20f || std::memcmp(&a,&b,32) ||
               std::memcmp(&a.slot,&b.slot,20))
            {
                std::fprintf(stderr,"SDF mesh direction %u: error %.9g\n",i,e);
                return false;
            }
            maxError=PxMax(e,maxError);
        }
        for(unsigned i=0;i<k;++i)
        {
            const auto& a=roots[i];
            const auto& b=output[i];
            float e=PxMax((a.a-b.a).abs().maxElement(),PxMax((a.b-b.b).abs().maxElement(),(a.c-b.c).abs().maxElement()));
            if(a.face!=b.face || a.pair!=b.pair || a.sub!=b.sub || !b.a.isFinite() || !b.b.isFinite() ||
               !b.c.isFinite() || !PxIsFinite(e) || e>0x1p-20f)
            {
                std::fprintf(stderr,"SDF mesh root %u: face %u/%u, pair %u/%u, error %.9g\n",i,a.face,b.face,a.pair,b.pair,e);
                return false;
            }
            maxError=PxMax(e,maxError);
        }
        std::printf("SDF mesh %u: %u managers, %u directions, %u roots, %u resident poses, max error %.9g\n",
                    step,managers,n,k,builder.residentCount(),maxError);
        return tree.check(status,8+step);
    }
};
} }
