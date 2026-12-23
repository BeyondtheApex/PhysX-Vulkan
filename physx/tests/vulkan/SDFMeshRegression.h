// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFMeshCases.h"
#include "SDFMeshes.h"
#include "SDFPatchRegression.h"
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
    bool overlapTest(std::istream& ref,bool empty)
    {
        auto jobs=probes(empty);
        const unsigned n=unsigned(jobs.size());
        std::vector<vk::SdfOverlap> expected(n);
        if(!ref.read(reinterpret_cast<char*>(expected.data()),n*sizeof(expected[0]))) return false;
        std::vector<PxU8> saved;
        return overlapBatch(jobs,expected,empty,false,saved) && overlapBatch(jobs,expected,empty,true,saved);
    }
    bool overlapBatch(const std::vector<Probe>& jobs,const std::vector<vk::SdfOverlap>& expected,
                      bool empty,bool repeat,std::vector<PxU8>& saved)
    {
        const unsigned n=unsigned(jobs.size());
        geometry.begin();
        for(auto* m:mesh) if(!geometry.collect(m)) return false;
        if(!geometry.prepare() || !builder.begin(n)) return false;
        unsigned active=0;
        for(unsigned i=0;i<n;++i)
        {
            const auto& job=jobs[i];
            const auto& a=job.a;
            const auto& b=job.b;
            PxTriangleMeshGeometry x(mesh[job.x],a.scale),y(mesh[job.y],b.scale);
            if(!builder.add(geometry,cache,{x,a.pose,a.margin,a.id,job.x,a.material},
                            {y,b.pose,b.margin,b.id,job.y,b.material},i,373u*i)) return false;
            if(expected[i].state>2) return false;
            if(expected[i].state)
            {
                if(job.x>=slots || job.y>=slots) return false;
                active+=mesh[job.x]->getNbTriangles()+mesh[job.y]->getNbTriangles();
            }
        }
        if(empty!=(active==0) || active>=builder.rootCount()) return false;
        // Only allocate frontier and output space for surviving pairs.
        // Every survivor in this corpus is dual, with no subdivision.
        const auto size=builder.pairBytes();
        const auto payload=sizeof(vk::SdfHit)*active;
        assembled.destroy(ctx.device);
        vk::SDFQueue pass(ctx);
        if(!assembled.create(ctx,size+sizeof(vk::SdfQueueStatus)+payload,true) ||
           !pass.reserve(PxMax(1u,active),active) || !pass.begin()) return false;
        auto cmd=pass.cmd;
        if(!geometry.record(cmd) || !builder.record(cmd,geometry,cache,atlas,slots) ||
           !builder.traverse(cmd,pass,atlas,slots)) return false;
        if(!empty && !repeat)
        {
            VkBufferCopy probe={0,0,sizeof(vk::SdfQueueStatus)};
            vkCmdCopyBuffer(cmd,pass.statusBuffer().handle,assembled.handle,1,&probe);
            probe={builder.dispatchOffset(),sizeof(vk::SdfQueueStatus),16};
            vkCmdCopyBuffer(cmd,builder.pairBuffer().handle,assembled.handle,1,&probe);
            VkMemoryBarrier wait={};
            wait.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            wait.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
            wait.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                                 0,1,&wait,0,nullptr,0,nullptr);
            if(!pass.finish()) return false;
            const auto& shortage=*static_cast<const vk::SdfQueueStatus*>(assembled.mapped);
            const auto* command=reinterpret_cast<const unsigned*>(&shortage+1);
            if(shortage.error!=vk::SdfQueueStatus::eROOT_OVERFLOW || shortage.requiredWork!=active ||
               shortage.published || shortage.levels[0].count || command[0] || command[3]!=active ||
               pass.grow(shortage) || !pass.begin()) return false;
            cmd=pass.cmd;
            if(!builder.retryRoots(cmd,geometry,atlas,shortage) || builder.retryRoots(cmd,geometry,atlas,shortage) ||
               builder.rootBuffer().size>=builder.rootCount()*sizeof(vk::SdfTriangle) ||
               !builder.traverse(cmd,pass,atlas,slots)) return false;
        }
        VkBufferCopy cp={0,0,size};
        vkCmdCopyBuffer(cmd,builder.pairBuffer().handle,assembled.handle,1,&cp);
        cp={0,size,sizeof(vk::SdfQueueStatus)};
        vkCmdCopyBuffer(cmd,pass.statusBuffer().handle,assembled.handle,1,&cp);
        if(payload)
        {
            cp={0,size+sizeof(vk::SdfQueueStatus),payload};
            vkCmdCopyBuffer(cmd,pass.contacts().handle,assembled.handle,1,&cp);
        }
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
        if(!pass.finish() || !geometry.publish()) return false;
        const auto* data=static_cast<const PxU8*>(assembled.mapped);
        const auto* pairs=reinterpret_cast<const vk::SdfPair*>(data);
        const auto* frames=reinterpret_cast<const vk::SdfFrame*>(data+builder.frameOffset());
        const auto* filter=reinterpret_cast<const vk::SdfOverlap*>(data+builder.overlapOffset());
        const auto* dispatch=reinterpret_cast<const PxU32*>(data+builder.dispatchOffset());
        const auto& status=*reinterpret_cast<const vk::SdfQueueStatus*>(data+size);
        unsigned first=0,dir=0,base=0,drift=0,survivors=0,differences=0;
        for(unsigned i=0;i<n;++i)
        {
            const auto& job=jobs[i];
            const auto& f=filter[i];
            const auto& e=expected[i];
            if(f.state>2 || !PxIsFinite(f.lower) || !PxIsFinite(f.upper) ||
               (f.state==0)!=(e.state==0) || (f.state==0 && f.lower<=job.a.margin+job.b.margin))
            {
                if(differences++<5)
                    std::fprintf(stderr,"SDF GJK %u: CUDA %u [%.9g,%.9g] Vulkan %u [%.9g,%.9g]\n",
                                 i,e.state,e.lower,e.upper,f.state,f.lower,f.upper);
            }
            drift+=unsigned(e.state!=f.state);
            if(i%128==0) base=first;
            const auto& frameData=frames[i];
            unsigned dirs=unsigned(job.x<slots)+unsigned(job.y<slots);
            if(frameData.manager!=i || frameData.seed!=i*373u || frameData.roots.first!=first ||
               frameData.directions.first!=dir || frameData.directions.count!=dirs ||
               f.localRoot!=first-base || dir+dirs>builder.pairCount()) return false;
            for(unsigned d=0;d<dirs;++d)
            {
                auto& p=pairs[dir++];
                unsigned src=(frameData.flip^d) ? job.y : job.x;
                unsigned countHere=f.state ? mesh[src]->getNbTriangles() : 0;
                if(p.manager!=i || p.roots.first!=first || p.roots.count!=countHere) return false;
                first+=countHere;
            }
            if(frameData.roots.count!=first-frameData.roots.first) return false;
            survivors+=unsigned(f.state!=0);
        }
        std::printf("SDF GJK: %u pairs, %u survivors, %u/%u roots, %u hits, %u keep mismatches, %u state differences\n",
                    n,survivors,first,builder.rootCount(),status.published,differences,drift);
        if(differences || drift || dir!=builder.pairCount() || first!=active || status.error || status.published>active ||
           status.requiredWork!=active || status.levels[0].count!=active || status.levels[0].children ||
           dispatch[0]*dispatch[1]!=(active+127)/128 || dispatch[2]!=1 || dispatch[3]!=active ||
           (status.published==0)!=empty) return false;
        // Compare the initial grow/retry result against an independent
        // submission using the retained allocation, including every hit.
        const auto bytes=size+sizeof(status)+status.published*sizeof(vk::SdfHit);
        if(!repeat) saved.assign(data,data+bytes);
        else if(saved.size()!=bytes || std::memcmp(saved.data(),data,size_t(bytes))) return false;
        const auto* hits=reinterpret_cast<const vk::SdfHit*>(data+size+sizeof(status));
        for(unsigned i=0;i<status.published;++i)
        {
            const auto& h=hits[i];
            if(h.sub || h.pair>=dir || h.root>=active || (i && h.root<=hits[i-1].root)) return false;
            const auto& p=pairs[h.pair];
            if(h.root-p.roots.first>=p.roots.count || !expected[p.manager].state || h.face>=p.roots.count)
                return false;
        }
        return true;
    }
    bool run(std::istream& ref,unsigned step,SolverCheck solve)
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
        PatchReplay patches(ctx);
        if(!patches.world.init(managers)) return false;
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
            if(!patches.pass.record(cmd,builder,pass,1.f) || !patches.capture(cmd) ||
               !patches.world.pass.record(cmd,builder,pass,patches.pass,patches.world.materials,materialSlots) ||
               !patches.world.capture(cmd)) return false;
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
            if(!pass.finish()) return false;
            const auto failure=static_cast<const vk::SdfQueueStatus*>(tree.readback.mapped)->error;
            return !fault || (patches.failed(failure) && patches.world.failed(failure));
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
        const auto* contacts=reinterpret_cast<const vk::SdfHit*>(&status+1);
        return tree.check(status,8+step) && patches.compare(ref,frames,managers,contacts,status.published) &&
               solve(patches.world);
    }
};
} }
