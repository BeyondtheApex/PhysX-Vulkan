// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFPatchCases.h"
#include "SDFPatches.h"
#include "SDFContactRegression.h"
#include <istream>
#include <cstdio>
#include <cstring>

namespace regression { namespace sdf {
struct PatchReplay
{
    vk::SDFPatches pass;
    ContactReplay world;
    vk::Buffer output,header,stream,descriptors;
    explicit PatchReplay(vk::Context& context):pass(context),world(context) {}
    ~PatchReplay()
    {
        output.destroy(pass.device);
        header.destroy(pass.device);
        stream.destroy(pass.device);
        descriptors.destroy(pass.device);
    }

    bool stress(std::istream& ref,bool dense)
    {
        PatchCases cases(dense);
        return batch(ref,cases,dense,!dense);
    }
    bool reports(std::istream& ref,SolverCheck solve)
    {
        ReportCases cases;
        if(!batch(ref,cases,false,false)) return false;
        const auto* loc=reinterpret_cast<const vk::SdfLocation*>(&world.status()+1);
        const unsigned n=cases.managers;
        return loc[n-1].patches==128 && loc[n-1].points==768 &&
               world.retry({pass.result(),descriptors,stream,world.materials,n,materialSlots}) && solve(world) && carry();
    }
    bool carry()
    {
        // Exercise multiple tiles of group sums and the extra workgroup
        // in a two-dimensional dispatch. Active pairs straddle every tile.
        constexpr unsigned n=65537,step=128,k=(n+step-1)/step;
        const size_t prefix=n*(sizeof(vk::SdfPair)+sizeof(vk::SdfSource));
        descriptors.destroy(pass.device);
        header.destroy(pass.device);
        if(!header.create(pass.ctx,sizeof(vk::SdfPatchStatus)+n*sizeof(vk::SdfManifold)+k*sizeof(vk::SdfPatch),true) ||
           !descriptors.create(pass.ctx,prefix+n*sizeof(vk::SdfFrame),true) || stream.size<k*sizeof(vk::SdfHit))
            return false;
        auto* s=static_cast<vk::SdfPatchStatus*>(header.mapped);
        auto* ranges=reinterpret_cast<vk::SdfManifold*>(s+1);
        auto* patches=reinterpret_cast<vk::SdfPatch*>(ranges+n);
        auto* frames=reinterpret_cast<vk::SdfFrame*>(static_cast<PxU8*>(descriptors.mapped)+prefix);
        auto* hits=static_cast<vk::SdfHit*>(stream.mapped);
        const PxVec3 normal(0,1,0);
        for(unsigned total : {k,0u})
        {
            *s={0,total,total,n};
            unsigned next=0;
            for(unsigned i=0;i<n;++i)
            {
                const unsigned active=total && i%step==0 ? 1 : 0;
                ranges[i]={{next,active},active,0,n-i,0,1,0};
                frames[i]={PxQuat(PxIdentity),PxVec3(float(i),0,0),1,n-i,0,1,0,{i,1},{next,active}};
                if(active)
                {
                    patches[next]={normal,-1,{next},1,0};
                    hits[next]={next,0,0,i,{PxVec3(0),-1,normal,3}};
                    ++next;
                }
            }
            if(!world.pass.reserve(n,total,total) ||
               !world.submit({header,descriptors,stream,world.materials,n,materialSlots})) return false;
            const auto& out=world.status();
            if(out.error || out.published!=n || out.requiredPoints!=total || out.requiredPatches!=total) return false;
            const auto* loc=reinterpret_cast<const vk::SdfLocation*>(&out+1);
            const auto* points=reinterpret_cast<const PxContact*>(
                static_cast<const PxU8*>(world.output.mapped)+world.pass.pointOffset());
            for(unsigned i=0;i<n;++i)
            {
                const auto& r=loc[i];
                const auto expected=ranges[i].patches;
                if(r.patch!=expected.first || r.firstPoint!=expected.first || r.manager!=n-i ||
                   r.patches!=expected.count || r.points!=expected.count ||
                   (r.points && points[r.firstPoint].contact.x!=float(i))) return false;
            }
        }
        std::printf("SDF reports: %u managers, %u sparse contacts then all empty\n",n,k);
        return true;
    }
    template<class T>
    bool batch(std::istream& ref,T& cases,bool dense,bool faults)
    {
        const unsigned n=cases.managers;
        const size_t offset=n*(sizeof(vk::SdfPair)+sizeof(vk::SdfSource));
        if(!world.init(n) || pass.begin() || pass.finish() || !pass.init() || !header.create(pass.ctx,sizeof(vk::SdfQueueStatus),true) ||
           !stream.create(pass.ctx,(cases.hits.size()+1)*sizeof(vk::SdfHit),true) ||
           !descriptors.create(pass.ctx,offset+sizeof(cases.frames),true)) return false;
        std::memset(descriptors.mapped,0,offset);
        auto* frames=reinterpret_cast<vk::SdfFrame*>(static_cast<PxU8*>(descriptors.mapped)+offset);
        auto submit=[&](unsigned error) {
            auto& queue=*static_cast<vk::SdfQueueStatus*>(header.mapped);
            queue={};
            unsigned size=unsigned(cases.hits.size());
            queue.requiredHits=queue.published=queue.levels[0].hits=size;
            for(unsigned i=1;i<9;++i) queue.levels[i].firstHit=size;
            std::memcpy(frames,cases.frames,sizeof(cases.frames));
            std::memcpy(stream.mapped,cases.hits.data(),size*sizeof(vk::SdfHit));
            if(!pass.begin() || pass.record(pass.cmd,header,stream,descriptors,n,n,0) ||
               !pass.record(pass.cmd,header,stream,descriptors,n,n,dense ? 100.f : 1.f) ||
               !capture(pass.cmd) ||
               !world.pass.record(pass.cmd,{pass.result(),descriptors,stream,world.materials,n,materialSlots}) ||
               !world.capture(pass.cmd)) return false;
            VkMemoryBarrier b={};
            b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                                 0,1,&b,0,nullptr,0,nullptr);
            if(!pass.finish()) return false;
            if(error && (!failed(error) || !world.failed(error)))
            {
                std::fprintf(stderr,"SDF patch fault: %u expected %u\n",status().error,error);
                return false;
            }
            return error || compare(ref,frames,n,cases.hits.data(),size);
        };
        if(faults)
        {
            auto more=cases.hits[127];
            more.setOrdinal(128*1024);
            more.contact.normal=PxVec3(0,0,-1);
            cases.hits.insert(cases.hits.begin()+128,more);
            if(!submit(vk::SdfPatchStatus::ePATCH_LIMIT)) return false;
            cases.hits.erase(cases.hits.begin()+128);
            const auto old=cases.hits[129].ordinal();
            cases.hits[129].setOrdinal(cases.hits[128].ordinal());
            if(!submit(vk::SdfPatchStatus::eINVALID_HIT)) return false;
            cases.hits[129].setOrdinal(old);
            cases.frames[n-1].directions.first=n;
            if(!submit(vk::SdfPatchStatus::eINVALID_FRAME)) return false;
            cases.frames[n-1].directions.first=n-1;
        }
        return submit(0);
    }
    bool capture(VkCommandBuffer cmd)
    {
        if(output.size<pass.resultBytes())
        {
            output.destroy(pass.device);
            if(!output.create(pass.ctx,pass.resultBytes(),true)) return false;
        }
        VkBufferCopy copy={0,0,pass.resultBytes()};
        vkCmdCopyBuffer(cmd,pass.result().handle,output.handle,1,&copy);
        return true;
    }
    const vk::SdfPatchStatus& status() const { return *static_cast<const vk::SdfPatchStatus*>(output.mapped); }
    bool failed(unsigned error) const
    {
        const auto& s=status();
        return error && s.error==error && !s.managers && !s.patches && !s.points;
    }
    bool compare(std::istream& ref,const vk::SdfFrame* frames,unsigned managers,const vk::SdfHit* hits,unsigned n)
    {
        const auto& s=status();
        if(s.error || s.managers!=managers)
        {
            std::fprintf(stderr,"SDF patches: error %u, %u/%u managers\n",s.error,s.managers,managers);
            return false;
        }
        const auto* ranges=reinterpret_cast<const vk::SdfManifold*>(&s+1);
        const auto* patches=reinterpret_cast<const vk::SdfPatch*>(ranges+managers);
        const auto capacity=(pass.resultBytes()-sizeof(s)-sizeof(*ranges)*managers)/sizeof(*patches);
        unsigned total=0,points=0,end=0;
        float maxPoint=0,maxNormal=0,maxDepth=0;
        for(unsigned i=0;i<managers;++i)
        {
            const auto& f=frames[i];
            const auto& r=ranges[i];
            unsigned patchCount;
            if(!ref.read(reinterpret_cast<char*>(&patchCount),sizeof(patchCount))) return false;
            if(r.error || r.patches.count!=patchCount || patchCount>128 || r.patches.first<end ||
               r.patches.first+patchCount>capacity || r.manager!=f.manager || r.material0!=f.material0 ||
               r.material1!=f.material1 || r.seed!=f.seed)
            {
                std::fprintf(stderr,"SDF patches manager %u: %u vs %u patches, first %u, error %u\n",
                             i,r.patches.count,patchCount,r.patches.first,r.error);
                return false;
            }
            end=r.patches.first+patchCount;
            total+=patchCount;
            unsigned kept=0;
            for(unsigned j=0;j<patchCount;++j)
            {
                PatchReference expected;
                if(!ref.read(reinterpret_cast<char*>(&expected),sizeof(expected))) return false;
                const auto& p=patches[r.patches.first+j];
                const float normal=(expected.normal.getXYZ()-p.normal).abs().maxElement();
                const float depth=PxAbs(expected.normal.w-p.deepest);
                if(!p.count || p.count>6 || p.count!=expected.count || !p.normal.isFinite() ||
                   !PxIsFinite(depth) || normal>0x1p-20f || depth>0x1p-23f)
                {
                    std::fprintf(stderr,"SDF patch %u/%u: %u vs %u points, normal %.9g depth %.9g\n",
                                 i,j,p.count,expected.count,normal,depth);
                    return false;
                }
                maxNormal=PxMax(normal,maxNormal);
                maxDepth=PxMax(depth,maxDepth);
                kept+=p.count;
                for(unsigned k=0;k<p.count;++k)
                {
                    if(p.hits[k]>=n) return false;
                    const auto& h=hits[p.hits[k]];
                    if(h.pair-f.directions.first>=f.directions.count) return false;
                    const auto& e=expected.points[k];
                    const float point=(e.getXYZ()-h.contact.point).abs().maxElement();
                    const float sep=PxAbs(e.w-h.contact.separation);
                    if(!PxIsFinite(point) || !PxIsFinite(sep) || point>0x1p-20f || sep>0x1p-23f)
                    {
                        std::fprintf(stderr,"SDF patch point %u/%u/%u hit %u: position %.9g separation %.9g\n",
                                     i,j,k,p.hits[k],point,sep);
                        return false;
                    }
                    maxPoint=PxMax(maxPoint,point);
                    maxDepth=PxMax(maxDepth,sep);
                }
            }
            if(kept!=r.points) return false;
            points+=kept;
        }
        std::printf("SDF patches: %u managers, %u hits, %u patches, %u points, max position %.9g normal %.9g depth %.9g\n",
                    managers,n,total,points,maxPoint,maxNormal,maxDepth);
        return s.patches==total && s.points==points && world.compare(ref,frames,managers);
    }
};
} }
