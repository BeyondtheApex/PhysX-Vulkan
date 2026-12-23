// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFContactCases.h"
#include "SDFContacts.h"
#include "PxContact.h"
#include <istream>
#include <cstdio>
#include <cstring>

namespace regression { namespace sdf {
struct ContactReplay
{
    vk::SDFContacts pass;
    vk::Buffer materials,output;
    explicit ContactReplay(vk::Context& ctx):pass(ctx) {}
    ~ContactReplay()
    {
        output.destroy(pass.device);
        materials.destroy(pass.device);
    }
    bool init(unsigned n)
    {
        if(!materials.create(pass.ctx,materialSlots*sizeof(vk::PrimitiveMaterial),true)) return false;
        auto* table=static_cast<vk::PrimitiveMaterial*>(materials.mapped);
        for(unsigned i=0;i<materialSlots;++i) table[i]=surfaceMaterial(i);
        return pass.reserve(n,128*n,768*n);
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
    const vk::SdfContactStatus& status() const { return *static_cast<const vk::SdfContactStatus*>(output.mapped); }
    bool failed(unsigned error) const { return error && status().error==error && !status().published; }

    bool submit(const vk::SdfContactInput& in)
    {
        if(!pass.begin() || !pass.record(pass.cmd,in) || !capture(pass.cmd)) return false;
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        return pass.finish();
    }

    bool retry(const vk::SdfContactInput& in)
    {
        // Keep the successful report as a byte-for-byte oracle. Start a
        // separate writer at zero capacity to force a physical reallocation.
        using Status=vk::SdfContactStatus;
        ContactReplay test(pass.ctx);
        auto& writer=test.pass;
        const unsigned n=pass.managers(),pc=status().requiredPatches,nc=status().requiredPoints;
        auto run=[&]() { return test.submit(in); };
        auto shortBuffer=[&](unsigned p,unsigned c,unsigned error) {
            return writer.reserve(n,p,c) && run() && test.failed(error) &&
                   test.status().requiredPatches==pc && test.status().requiredPoints==nc &&
                   writer.grow(test.status());
        };
        if(!pc || !nc || writer.reserve(n,PX_MAX_U32,nc) ||
           !shortBuffer(0,0,Status::ePATCH_SPACE|Status::ePOINT_SPACE) ||
           !shortBuffer(pc-1,nc,Status::ePATCH_SPACE) || !shortBuffer(pc,nc-1,Status::ePOINT_SPACE)) return false;
        // An oversized region must be reusable by the other region without
        // growing the allocation or retaining gaps in the new layout.
        const auto exact=writer.resultBytes();
        if(!shortBuffer(pc-1,nc+4,Status::ePATCH_SPACE) || writer.resultBytes()!=exact ||
           !shortBuffer(pc+1,nc-1,Status::ePOINT_SPACE) || writer.resultBytes()!=exact) return false;
        auto* table=static_cast<vk::PrimitiveMaterial*>(materials.mapped);
        table[1].frictionMode=4;
        if(!run() || !test.failed(Status::eMATERIAL) || writer.grow(test.status())) return false;
        table[1]=surfaceMaterial(1);
        auto* hits=static_cast<vk::SdfHit*>(in.hits.mapped);
        const auto owner=hits[0].pair;
        hits[0].pair=n;
        if(!run() || !test.failed(Status::eBAD_CONTACT) || writer.grow(test.status())) return false;
        hits[0].pair=owner;
        if(!run() || writer.grow(test.status())) return false;
        const auto* a=static_cast<const PxU8*>(output.mapped);
        const auto* b=static_cast<const PxU8*>(test.output.mapped);
        if(std::memcmp(a,b,pass.patchOffset()+pc*sizeof(PxContactPatch)) ||
           std::memcmp(a+pass.pointOffset(),b+writer.pointOffset(),nc*sizeof(PxContact)) ||
           std::memcmp(a+pass.forceOffset(),b+writer.forceOffset(),nc*sizeof(float))) return false;
        std::printf("SDF reports: capacity, material and ownership faults recovered byte-exactly\n");
        return true;
    }

    bool compare(std::istream& ref,const vk::SdfFrame* frames,unsigned managers)
    {
        const auto& s=status();
        if(s.error || s.published!=managers)
        {
            std::fprintf(stderr,"SDF reports: error %u, %u/%u managers\n",s.error,s.published,managers);
            return false;
        }
        const auto* data=static_cast<const PxU8*>(output.mapped);
        const auto* locations=reinterpret_cast<const vk::SdfLocation*>(data+pass.locationOffset());
        const auto* patches=reinterpret_cast<const PxContactPatch*>(data+pass.patchOffset());
        const auto* points=reinterpret_cast<const PxContact*>(data+pass.pointOffset());
        const auto* forces=reinterpret_cast<const float*>(data+pass.forceOffset());
        unsigned pc=0,nc=0;
        float maxNormal=0,maxPoint=0,maxDepth=0;
        for(unsigned i=0;i<managers;++i)
        {
            unsigned row[4];
            if(!ref.read(reinterpret_cast<char*>(row),sizeof(row))) return false;
            const auto& r=locations[i];
            if(r.patch!=pc || r.firstPoint!=nc || r.manager!=frames[i].manager || r.state!=row[0] ||
               r.touchChanged!=row[1] || r.patchChanged!=row[2] || r.patches!=((row[0]>>8)&255) ||
               r.points!=row[3] || r.patches>128 || r.points>768)
            {
                std::fprintf(stderr,"SDF report %u: %08x %u %u %u vs %08x %u %u %u\n",i,r.state,
                             r.touchChanged,r.patchChanged,r.points,row[0],row[1],row[2],row[3]);
                return false;
            }
            unsigned start=0;
            for(unsigned j=0;j<r.patches;++j)
            {
                PxContactPatch e;
                if(!ref.read(reinterpret_cast<char*>(&e),sizeof(e))) return false;
                const auto& p=patches[pc++];
                const float normal=(p.normal-e.normal).abs().maxElement();
                if(!p.normal.isFinite() || !e.normal.isFinite() || normal>0x1p-20f ||
                   std::memcmp(&p,&e,16) || std::memcmp(&p.restitution,&e.restitution,26) ||
                   p.startContactIndex!=start || p.materialIndex0!=frames[i].material0 ||
                   p.materialIndex1!=frames[i].material1)
                {
                    std::fprintf(stderr,"SDF world patch %u/%u: normal %.9g start %u/%u flags %u/%u\n",
                                 i,j,normal,p.startContactIndex,e.startContactIndex,p.materialFlags,e.materialFlags);
                    return false;
                }
                start+=p.nbContacts;
                maxNormal=PxMax(maxNormal,normal);
            }
            if(start!=r.points) return false;
            for(unsigned j=0;j<r.points;++j,++nc)
            {
                PxContact e;
                if(!ref.read(reinterpret_cast<char*>(&e),sizeof(e))) return false;
                const auto& p=points[nc];
                const float pos=(p.contact-e.contact).abs().maxElement(),sep=PxAbs(p.separation-e.separation);
                if(!p.contact.isFinite() || !e.contact.isFinite() || !PxIsFinite(sep) || forces[nc]!=0 ||
                   pos>0x1p-20f || sep>0x1p-23f)
                {
                    std::fprintf(stderr,"SDF world contact %u/%u: position %.9g depth %.9g\n",i,j,pos,sep);
                    return false;
                }
                maxPoint=PxMax(maxPoint,pos);
                maxDepth=PxMax(maxDepth,sep);
            }
        }
        std::printf("SDF reports: %u managers, %u patches, %u points, max position %.9g normal %.9g depth %.9g\n",
                    managers,pc,nc,maxPoint,maxNormal,maxDepth);
        return pc==s.requiredPatches && nc==s.requiredPoints;
    }
};
using SolverCheck=bool (*)(ContactReplay&);
} }
