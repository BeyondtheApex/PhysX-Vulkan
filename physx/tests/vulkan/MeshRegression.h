// SPDX-License-Identifier: Apache-2.0
#pragma once

bool runMeshes(vk::Context& ctx,std::istream& ref,bool spheres)
{
    namespace test=regression::mesh;
    vk::MeshMidphase pass(ctx);
    if(!pass.init()) return false;
    vk::TriangleMeshes geometry;
    unsigned bases[3]={};
    for(unsigned i=0;i<3;i++) {
        auto* mesh=test::cook(i);
        if(!mesh) return false;
        const bool ok=geometry.append(*mesh,bases[i]);
        mesh->release();
        if(!ok) {
            std::fprintf(stderr,"BV32 packing failed at mesh %u\n",i);
            return false;
        }
    }
    unsigned dummy=0,records=geometry.size();
    auto* noGpu=test::cook(0,false);
    if(!noGpu) return false;
    const bool accepted=geometry.append(*noGpu,dummy);
    noGpu->release();
    if(accepted || geometry.size()!=records) return false;
    std::vector<vk::MeshQuery> data;
    for(unsigned i=0;i<test::queries;i++) {
        auto q=test::query(i,spheres);
        q.meshBase=bases[test::meshIndex(i)];
        data.push_back(q);
    }
    unsigned total=0;
    if(!ref.read(reinterpret_cast<char*>(&total),4) || !total || total>1000000) return false;
    std::vector<vk::MeshCandidate> expected(total);
    if(!ref.read(reinterpret_cast<char*>(expected.data()),total*sizeof(expected[0]))) return false;
    std::vector<vk::SphereTriangle> reference(spheres ? total : 0);
    if(spheres && !ref.read(reinterpret_cast<char*>(reference.data()),total*sizeof(reference[0]))) return false;
    DeviceBuffers io(ctx);
    auto* d=io.device;
    auto* h=io.host;
    const auto cmd=pass.cmd;
    vk::MeshStream s={d[0],d[1],d[2],d[3],records,test::queries,total,spheres};
    std::vector<unsigned char> initial(size_t(s.candidateBytes())+sizeof(expected[0]),0xcd);
    auto submit=[&](unsigned error,bool first,bool resetQueries) {
        const unsigned required=unsigned(std::lower_bound(expected.begin(),expected.end(),s.pairs,
            [](const vk::MeshCandidate& hit,unsigned count) { return hit.manager<count; })-expected.begin());
        if(!pass.begin()) return false;
        if(first && (!io.upload(cmd,0,geometry.data(),records*16) ||
                     !io.upload(cmd,2,nullptr,size_t(s.scratchBytes()),spheres) ||
                     !io.upload(cmd,3,initial.data(),initial.size()))) return false;
        if(resetQueries && !io.upload(cmd,1,data.data(),data.size()*sizeof(data[0]))) return false;
        if(first) {
            auto bad=s;
            ++bad.records;
            if(pass.record(cmd,bad)) return false;
            bad.records=records;
            bad.capacity=total+2;
            if(pass.record(cmd,bad)) return false;
            vk::MeshStream alias={d[0],d[1],d[2],d[2],records,test::queries,0};
            if(pass.record(cmd,alias)) return false;
            if(spheres) {
                if(!io.upload(cmd,4,nullptr,size_t(s.scratchBytes()))) return false;
                vk::MeshStream noIndirect={d[0],d[1],d[4],d[3],records,test::queries,total,true};
                if(pass.record(cmd,noIndirect)) return false;
            }
        }
        if(!pass.record(cmd,s)) return false;
        barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT);
        io.download(cmd,2,2);
        io.download(cmd,3,3);
        barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
        if(!pass.finish()) return false;
        const auto& status=*static_cast<const vk::MeshStatus*>(h[2].mapped);
        if(status.error!=error || status.requiredHi || status.reserved ||
           ((error==4 || error==0) && status.requiredLo!=required)) {
            std::fprintf(stderr,"Mesh error %u expected %u, pairs %u expected %u\n",
                         status.error,error,status.requiredLo,required);
            return false;
        }
        const unsigned jobs=error ? 0 : (required+127)/128;
        if(status.groupsX!=std::min(jobs,65535u) || status.groupsY!=(jobs+65534)/65535 ||
           status.groupsZ!=unsigned(s.pairs!=0) || status.pad) return false;
        if(error) return checkBytes(h[3].mapped,initial.data(),initial.size(),"Rejected mesh output");
        const auto* ranges=reinterpret_cast<const vk::MeshRange*>(&status+1);
        const auto* hits=static_cast<const vk::MeshCandidate*>(h[3].mapped);
        unsigned k=0,empty=0;
        for(unsigned i=0;i<s.pairs;i++) {
            unsigned start=k;
            while(k<required && expected[k].manager==i) {
                if(std::memcmp(hits+k,&expected[k],sizeof(*hits))) {
                    const auto& a=hits[k];
                    const auto& b=expected[k];
                    std::fprintf(stderr,"Mesh %u rank %u: CUDA tri/face/material/source %u/%u/%u/%u Vulkan %u/%u/%u/%u\n",
                        i,k-start,b.triangle,b.face,b.material,b.sourceFace,a.triangle,a.face,a.material,a.sourceFace);
                    return false;
                }
                k++;
            }
            if(start==k) empty++;
            if(ranges[i].count!=k-start || ranges[i].offset!=start || ranges[i].high || ranges[i].reserved)
                return false;
        }
        if(k!=required || std::memcmp(hits+k,initial.data(),(total-k)*sizeof(*hits))) return false;
        const auto* results=reinterpret_cast<const vk::SphereTriangle*>(hits+total);
        if(std::memcmp(results+unsigned(spheres)*k,initial.data(),
                       (1+unsigned(spheres)*(total-k))*sizeof(*results))) return false;
        if(spheres) {
            constexpr float limit=8*std::numeric_limits<float>::epsilon();
            unsigned contacts=0,deferred=0,edges=0,errors=0,kept=0;
            float maxNormal=0,maxDepth=0;
            bool zeroDepth=false,atLimit=false,inside=false;
            for(unsigned j=0;j<k;j++) {
                const auto& a=results[j];
                const auto& b=reference[j];
                const auto u=a.normalDepth,v=b.normalDepth;
                const float dn=std::max({std::abs(u.x-v.x),std::abs(u.y-v.y),std::abs(u.z-v.z)});
                const float dd=std::abs(u.w-v.w);
                maxNormal=std::max(maxNormal,dn);
                maxDepth=std::max(maxDepth,dd);
                if(a.index!=b.index || a.searchKey!=b.searchKey || a.deferredFeature!=b.deferredFeature ||
                   a.filteredIndex!=b.filteredIndex || !std::isfinite(u.x+u.y+u.z) || !std::isfinite(u.w) || dn>limit ||
                   ((b.index>>27) ? dd>limit : dd!=0)) {
                    if(++errors<=5)
                        std::fprintf(stderr,"Mesh %u triangle %u: CUDA %08x/%08x/%08x/%08x %.9g %.9g %.9g %.9g, "
                                     "Vulkan %08x/%08x/%08x/%08x %.9g %.9g %.9g %.9g\n",hits[j].manager,hits[j].triangle,
                                     b.index,b.searchKey,b.deferredFeature,b.filteredIndex,v.x,v.y,v.z,v.w,
                                     a.index,a.searchKey,a.deferredFeature,a.filteredIndex,u.x,u.y,u.z,u.w);
                }
                if(hits[j].query==24 && !u.w && (a.index>>27)) zeroDepth=true;
                if(hits[j].query==48) atLimit=true;
                if(hits[j].query==72 && (a.index>>27)) inside=true;
                if((hits[j].query==48 || hits[j].query==96) && (a.index>>27)) return false;
                kept+=unsigned((a.filteredIndex>>27)!=0);
                contacts+=unsigned((a.index>>27)!=0);
                deferred+=a.index>>31;
                edges+=a.deferredFeature>>31;
            }
            if(errors || s.pairs==test::queries)
                std::printf("Mesh spheres: %u contacts, %u deferred (%u edges), %u kept, %u mismatches, max |dN| %.9g |dD| %.9g\n",
                            contacts,deferred,edges,kept,errors,maxNormal,maxDepth);
            if(s.pairs==test::queries && (!zeroDepth || !atLimit || !inside)) {
                std::fprintf(stderr,"Mesh boundary coverage: zero %d exact %d inside %d\n",zeroDepth,atLimit,inside);
                return false;
            }
            if(errors || (s.pairs==test::queries && (!edges || edges>=deferred || deferred>=contacts || !kept || kept>=contacts))) return false;
        }
        if(s.pairs==test::queries) {
            if(!empty) return false;
            std::printf("BV32 Vulkan: %u queries, %u empty, %u ordered triangles, exact face/material/remap\n",
                        s.pairs,empty,total);
        }
        return true;
    };
    const auto last=data.back();
    data.back().scale.y=0;
    if(!submit(1,true,true)) return false;
    if(spheres) {
        data.back()=last;
        data.back().shapePos.w=0;
        if(!submit(1,false,true)) return false;
    }
    data.back()=last;
    data.back().meshBase=records-1;
    if(!submit(2,false,true)) return false;
    data.back()=last;
    s.capacity=0;
    if(!submit(4,false,true)) return false;
    s.capacity=total-1;
    if(!submit(4,false,true)) return false;
    s.capacity=total;
    for(unsigned size:{0u,1u,31u,32u,33u,1023u,1024u,1025u}) {
        s.pairs=size;
        if(!submit(0,false,false)) return false;
    }
    s.pairs=test::queries;
    if(!submit(0,false,false)) return false;
    // Repeat in place and verify the exact same stream and ranks.
    return submit(0,false,false);
}
