// SPDX-License-Identifier: Apache-2.0
#pragma once

// The same unit cube used by the upstream layOutBoxHull, encoded as one
// shared mesh. Its PCM history must match the optimized box path even
// when hull and box jobs are interleaved and reordered every frame.
static std::vector<vk::HullRecord> unitHull()
{
    const vk::TgsVector values[]={
        {1,1,1,1},{0,0,0,0},
        {-1,1,-1,0},{1,1,-1,0},{1,-1,-1,0},{-1,-1,-1,0},
        {-1,-1,1,0},{-1,1,1,0},{1,-1,1,0},{1,1,1,0},
        {0,0,-1,-1},{-1,0,0,-1},{0,-1,0,-1},{0,1,0,-1},{0,0,1,-1},{1,0,0,-1}};
    const vk::HullRecord features[]={
        {0,4,4,0},{4,4,1,0},{8,4,0,0},{12,4,2,0},{16,4,0,0},{20,4,0,0},
        {0,3,0,1},{0,1,3,0},{1,3,5,0},{0,5,1,2},{3,5,7,1},{0,2,2,3},
        {2,5,2,6},{1,2,3,4},{1,4,4,5},{2,4,6,4},{3,4,5,7},{4,5,6,7},
        {0,1,2,3},{4,5,0,3},{4,3,2,6},{7,1,0,5},{7,5,4,6},{7,6,2,1},
        {0,0,0,0x3f800000}};
    std::vector<vk::HullRecord> records(17);
    records[0]={8,6,12,24};
    std::memcpy(records.data()+1,values,sizeof(values));
    records.insert(records.end(),std::begin(features),std::end(features));
    return records;
}

bool runPrimitives(vk::Context& ctx,std::istream& ref)
{
    vk::PrimitiveNphase pass(ctx);
    if(!pass.init() || !testContactEvents()) return false;
    SceneContacts scene;
    auto cmd=pass.cmd;
    ContactStats stats;
    unsigned total=0,single=0,dual=0,touches=0,patches=0,types=0,reported=0;
    {
        DeviceBuffers empty(ctx);
        auto* d=empty.device;
        const uint32_t dirty=0xffffffffu;
        vk::PrimitiveStream none={d[0],d[1],d[2],d[3],0,0,0,0,0,&d[4]};
        vk::ContactChangeHeader header={dirty,dirty,dirty,dirty,dirty,dirty,dirty,dirty};
        if(!pass.begin() || !empty.upload(cmd,3,&dirty,4) || !empty.upload(cmd,4,&header,sizeof(header)) ||
           !pass.record(cmd,none)) return false;
        barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
        empty.download(cmd,3,3);
        empty.download(cmd,4,4);
        barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
        header={};
        if(!pass.finish() || *static_cast<const uint32_t*>(empty.host[3].mapped)!=0 ||
           !checkBytes(empty.host[4].mapped,&header,sizeof(header),"empty event header")) return false;
    }
    auto submit=[&](DeviceBuffers& io,regression::primitive::Case& c,bool first,unsigned expectedStatus,
                    unsigned limit=2u,bool pcm=false,unsigned meshCase=0,bool averagePoint=false) {
        const bool hullBatch=c.shapes.size()>=2 && c.shapes[1].type==5;
        auto geometry=meshCase || hullBatch ? unitHull() : std::vector<vk::HullRecord>();
        if(hullBatch)
        {
            for(auto& s:c.shapes) if(s.type==5) s.reserved[1]=unsigned(geometry.size()-1);
        }
        else if(meshCase)
        {
            for(unsigned i=0;i<c.pairs.size();i+=2) {
                auto& s=c.shapes[2*i];
                s.type=5;
                s.reserved[1]=unsigned(geometry.size()-1);
            }
            if(meshCase==2) geometry[17].y=33; // too many vertices
            if(meshCase==3) geometry[23].x=6;  // missing adjacent face
            if(meshCase==4) geometry[40].w=8;  // invalid final vertex
            if(meshCase==5) geometry.back().w=0;
            if(meshCase==6) geometry[0].z=0xffffffffu;
            if(meshCase==7) c.shapes[0].reserved[0]=0xffffffffu;
            if(meshCase==8) c.shapes[0].z=0;
        }
        auto bytes=c.pack();
        const auto n=uint32_t(c.pairs.size());
        auto* d=io.device;
        auto* h=io.host;
        const size_t prefix=n*sizeof(c.results[0]);
        vk::PrimitiveStream input={d[0],d[1],d[2],d[3],n,uint32_t(c.shapes.size()),
                                   uint32_t(c.materials.size()),uint32_t(c.poses.size()),0,&d[4],&d[5]};
        input.pointLimit=limit;
        input.pcmPairs=pcm ? n : 0;
        input.averagePoint=averagePoint;
        input.previousPcmPairs=first ? 0 : input.pcmPairs;
        if(pcm)
        {
            input.remap=true;
            input.previousPairs=n;
            std::vector<vk::PrimitiveRemap> mapping(n+(n&1));
            for(unsigned i=0;i<n;i++) mapping[i]={first ? i : n-i-1,0};
            const auto* src=reinterpret_cast<const char*>(mapping.data());
            bytes.insert(bytes.end(),src,src+mapping.size()*sizeof(mapping[0]));
        }
        if(!geometry.empty())
        {
            input.hullPairs=hullBatch ? n : (n+1)/2;
            if(hullBatch && c.shapes[0].type>=3) input.polyPairs=n;
            if(meshCase==9) --input.hullPairs;
            if(meshCase==10) --input.polyPairs;
            input.hullRecords=unsigned(geometry.size());
            const auto* src=reinterpret_cast<const char*>(geometry.data());
            bytes.insert(bytes.end(),src,src+geometry.size()*sizeof(geometry[0]));
        }
        std::vector<unsigned char> initial(size_t(input.contactBytes()));
        std::memcpy(initial.data(),c.results.data(),prefix);
        if(!pass.begin() || !io.upload(cmd,0,bytes.data(),bytes.size()) ||
           !io.upload(cmd,1,c.poses.data(),c.poses.size()*sizeof(c.poses[0])) ||
           !io.upload(cmd,2,first ? initial.data() : nullptr,initial.size()) ||
           !io.upload(cmd,3,nullptr,input.statusBytes()) || !io.upload(cmd,4,nullptr,vk::ContactChanges::bytes(n)) ||
           !io.upload(cmd,5,nullptr,vk::ContactChanges::reportBytes(n,limit))) return false;
        if(first)
        {
            vk::PrimitiveStream alias={d[0],d[1],d[2],d[2],n,input.shapes,input.materials,input.transforms};
            vk::PrimitiveStream shortStream={d[0],d[1],d[2],d[3],n+1,input.shapes,input.materials,input.transforms};
            shortStream.remap=input.remap;
            shortStream.previousPairs=input.previousPairs;
            shortStream.hullRecords=input.hullRecords;
            if(pass.record(cmd,alias) || pass.record(cmd,shortStream)) return false;
            auto bad=input;
            if(input.hullPairs)
            {
                ++bad.hullRecords;
                if(pass.record(cmd,bad)) return false;
                --bad.hullRecords;
                bad.hullPairs=input.pcmPairs+1;
                if(pass.record(cmd,bad)) return false;
                bad.hullPairs=input.hullPairs;
                bad.polyPairs=bad.hullPairs+1;
                if(pass.record(cmd,bad)) return false;
                bad.polyPairs=input.polyPairs;
            }
            bad.pointLimit=5;
            if(pass.record(cmd,bad)) return false;
            bad.pointLimit=limit;
            vk::Buffer truncated=d[2];
            truncated.size-=16;
            vk::PrimitiveStream shortContacts={d[0],d[1],truncated,d[3],n,input.shapes,input.materials,input.transforms};
            shortContacts.pointLimit=limit;
            shortContacts.pcmPairs=input.pcmPairs;
            if(pass.record(cmd,shortContacts)) return false;
            bad.changes=&d[2];
            if(pass.record(cmd,bad)) return false;
            vk::Buffer shortOutput=d[4];
            shortOutput.size-=4;
            bad.changes=&shortOutput;
            if(pass.record(cmd,bad)) return false;
            shortOutput=d[5];
            shortOutput.size-=16;
            bad.changes=&d[4];
            bad.reports=&shortOutput;
            if(pass.record(cmd,bad)) return false;
        }
        if(pcm && expectedStatus==32) --input.pcmPairs;
        if(!pass.record(cmd,input)) return false;
        constexpr auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,copy=VK_PIPELINE_STAGE_TRANSFER_BIT;
        barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,copy,VK_ACCESS_TRANSFER_READ_BIT);
        for(unsigned i=0;i<6;++i) io.download(cmd,i,i);
        barrier(cmd,copy,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
        if(!pass.finish()) return false;
        const auto code=*static_cast<const uint32_t*>(h[3].mapped);
        if(code!=expectedStatus || !checkBytes(h[0].mapped,bytes.data(),bytes.size(),"NP pairs/shapes") ||
           !checkBytes(h[1].mapped,c.poses.data(),h[1].size,"NP transforms"))
        {
            std::fprintf(stderr,"Primitive status %u expected %u\n",code,expectedStatus);
            return false;
        }
        vk::ContactChangeHeader expected={expectedStatus,n,0,0,0,0,0,0};
        if(!expectedStatus && !ref.read(reinterpret_cast<char*>(&expected),sizeof(expected))) return false;
        const auto* packet=static_cast<const char*>(h[4].mapped);
        if(!checkBytes(packet,&expected,sizeof(expected),"NP change header"))
        {
            if(!expectedStatus && expected.pairs==n && expected.total<=2*n)
            {
                ref.seekg(sizeof(vk::ContactChange)*expected.total,std::ios::cur);
                if(!ref.read(reinterpret_cast<char*>(c.results.data()),prefix)) return false;
                const auto* actual=static_cast<const vk::PrimitiveContact*>(h[2].mapped);
                unsigned shown=0;
                for(unsigned i=0;i<n && shown<24;++i) if(c.results[i].count!=actual[i].count)
                {
                    const auto& a=actual[i];
                    const auto& r=c.results[i];
                    std::fprintf(stderr,"Pair %u counts %u/%u sep %.9g/%.9g normal %.9g %.9g %.9g / %.9g %.9g %.9g\n",
                        i,r.count,a.count,r.points[0].w,a.points[0].w,r.normalRestitution.x,r.normalRestitution.y,
                        r.normalRestitution.z,a.normalRestitution.x,a.normalRestitution.y,a.normalRestitution.z);
                    ++shown;
                }
            }
            return false;
        }
        if(expectedStatus) return checkBytes(h[2].mapped,initial.data(),h[2].size,"NP rejected result");
        if(expected.pairs!=n || expected.total>2*n || expected.active>n || expected.points>limit*n) return false;
        std::vector<vk::ContactChange> changes(expected.total);
        const auto bytesChanged=sizeof(vk::ContactChange)*expected.total;
        if(bytesChanged && (!ref.read(reinterpret_cast<char*>(changes.data()),bytesChanged) ||
           !checkBytes(packet+sizeof(expected),changes.data(),bytesChanged,"NP lost/found events"))) return false;
        const auto* active=reinterpret_cast<const vk::ActiveContact*>(packet+vk::ContactChanges::activeOffset(n));
        const auto* reports=static_cast<const PxContactPatch*>(h[5].mapped);
        const auto* points=reinterpret_cast<const PxContact*>(reports+n);
        const auto& header=*reinterpret_cast<const vk::ContactChangeHeader*>(packet);
        std::vector<PxsContactManagerOutput> outputs(n);
        for(auto& out:outputs) { out.flags=0x5a5a; out.nbContacts=0xffff; }
        auto bind=[&](size_t size) {
            return vk::ContactEvents::bindReports(header,h[4].size,static_cast<PxU8*>(h[5].mapped),size,
                                                  nullptr,0,outputs.data(),n,limit);
        };
        if(bind(h[5].size-1)) return false;
        // Reject corrupt records at the end without publishing a partial batch.
        auto* locations=reinterpret_cast<vk::ContactLocation*>(static_cast<char*>(h[4].mapped)+
                                                              vk::ContactChanges::locationOffset(n));
        locations[n-1].state^=0x30000u;
        if(bind(h[5].size)) return false;
        locations[n-1].state^=0x30000u;
        locations[n-1].firstPoint^=1;
        if(bind(h[5].size)) return false;
        locations[n-1].firstPoint^=1;
        for(const auto& out:outputs) if(out.nbContacts!=0xffff) return false;
        if(!bind(h[5].size)) return false;
        unsigned firstPoint=0,rank=0;
        std::vector<vk::TgsVector> extra((limit-2)*n);
        if(!ref.read(reinterpret_cast<char*>(c.results.data()),prefix) ||
           (extra.size() && !ref.read(reinterpret_cast<char*>(extra.data()),extra.size()*sizeof(extra[0])))) return false;
        if(!scene.publish(header,c,outputs.data(),limit))
        {
            std::fprintf(stderr,"Contact manager publication failed for %u pairs at %u\n",n,total);
            return false;
        }
        const auto* actual=static_cast<const vk::PrimitiveContact*>(h[2].mapped);
        std::vector<bool> occupied(n);
        for(unsigned i=0;i<n;++i)
        {
            auto& r=c.results[i];
            const auto& a=actual[i];
            if(pcm)
            {
                if(!a.pcmSlot || a.pcmSlot>n || occupied[a.pcmSlot-1]) return false;
                occupied[a.pcmSlot-1]=true;
                r.pcmSlot=a.pcmSlot;
            }
            const auto* more=reinterpret_cast<const vk::TgsVector*>(actual+n);
            auto point=[&](unsigned j) -> const vk::TgsVector& { return j<2 ? a.points[j] : more[4*i+j-2]; };
            const auto& out=outputs[i];
            if(out.flags!=0x5a5a || out.contactForces || out.nbContacts!=a.count ||
               std::memcmp(&out.allflagsStart,&a.state,4) ||
               (!a.count && (out.contactPoints || out.contactPatches))) return false;
            if(a.count!=r.count)
            {
                std::fprintf(stderr,"Primitive %u count CUDA=%u Vulkan=%u\n",i,r.count,a.count);
                return false;
            }
            if(a.count)
            {
                if(rank>=expected.active || active[rank].slot!=i || active[rank].firstPoint!=firstPoint ||
                   firstPoint+a.count>expected.points) return false;
                const auto& patch=reports[rank++];
                PxContactStreamIterator it(out.contactPatches,out.contactPoints,nullptr,out.nbPatches,out.nbContacts);
                if(!it.hasNextPatch()) return false;
                it.nextPatch();
                if(it.hasNextPatch() || it.getContactNormal()!=patch.normal) return false;
                for(unsigned j=0;j<a.count;++j)
                {
                    if(!it.hasNextContact()) return false;
                    it.nextContact();
                    if(it.getContactPoint()!=points[firstPoint+j].contact || it.getSeparation()!=point(j).w ||
                       !checkBytes(points+firstPoint+j,&point(j),16,"SDK contact point")) return false;
                }
                if(it.hasNextContact()) return false;
                const auto& scale=patch.mMassModification;
                if(patch.startContactIndex!=0 || patch.nbContacts!=a.count || patch.internalFlags!=0 ||
                   patch.materialFlags!=a.flags || patch.materialIndex0!=a.material0 || patch.materialIndex1!=a.material1 ||
                   patch.staticFriction!=a.staticFriction || patch.dynamicFriction!=a.dynamicFriction ||
                   patch.damping!=a.damping || scale.linear0!=1 || scale.linear1!=1 || scale.angular0!=1 || scale.angular1!=1 ||
                   !checkBytes(&patch.normal,&a.normalRestitution,16,"SDK contact patch")) return false;

                firstPoint+=a.count;
                stats.vector(a.normalRestitution,r.normalRestitution,"normal",i);
                for(unsigned j=0;j<a.count;++j)
                {
                    auto& expectedPoint=j<2 ? r.points[j] : extra[4*i+j-2];
                    stats.vector(point(j),expectedPoint,"point",i);
                    stats.sample(point(j).w,expectedPoint.w,"separation",i);
                    expectedPoint.w=point(j).w;
                }
                types|=1u<<(i%12);
            }
            if(!stats.valid || !checkBytes(&a,&r,sizeof(a),"NP contact"))
            {
                std::fprintf(stderr,"Primitive %u of %u global %u\n",i,n,total);
                return false;
            }
            ++total;
            single+=a.count==1;
            dual+=a.count==2;
            touches+=a.touchChanged;
            patches+=a.patchChanged;
        }
        reported+=firstPoint;
        return rank==expected.active && firstPoint==expected.points;
    };
    {
        DeviceBuffers io(ctx);
        auto c=regression::primitive::boxCases();
        if(!scene.init(c) || !submit(io,c,true,0,6)) return false;
        unsigned counts[7]={};
        for(const auto& r:c.results) ++counts[r.count];
        std::printf("Box contacts: %u pairs, counts 0..6: %u %u %u %u %u %u %u, max abs %.9g\n",
                    total,counts[0],counts[1],counts[2],counts[3],counts[4],counts[5],counts[6],double(stats.maxAbs));
        for(unsigned n:counts) if(!n) return false;
        stats=ContactStats();
        total=single=dual=touches=patches=types=reported=0;
    }
    {
        using namespace regression::primitive;
        const auto planeStart=ref.tellg();
        for(unsigned fault=2;fault<=9;++fault)
        {
            DeviceBuffers bad(ctx);
            Case invalid(planeCount);
            planeCases(invalid,0);
            if(!submit(bad,invalid,true,64,6,true,fault))
            {
                std::fprintf(stderr,"Invalid hull case %u did not preserve the batch\n",fault);
                return false;
            }
        }
        std::puts("Hull input validation: 8 faults rejected, prior contacts preserved");
        for(unsigned mixed=0;mixed<2;++mixed)
        {
            DeviceBuffers io(ctx);
            if(mixed) ref.seekg(planeStart);
            Case c(planeCount);
            for(unsigned step=0;step<planeSteps;step++)
            {
                if(step) std::reverse(c.results.begin(),c.results.end());
                planeCases(c,step);
                if(!mixed && !step && !submit(io,c,true,32,6,true))
                {
                    std::fprintf(stderr,"Plane PCM capacity guard failed\n");
                    return false;
                }
                if(!scene.init(c) || !submit(io,c,!step,0,6,true,mixed))
                {
                    std::fprintf(stderr,"Plane PCM migration failed at step %u\n",step);
                    return false;
                }
            }
            std::printf("%s PCM: %u pairs, %u points, max abs %.9g\n",
                        mixed ? "Mixed hull/box-plane" : "Box-plane",total,reported,double(stats.maxAbs));
            stats=ContactStats();
            total=single=dual=touches=patches=types=reported=0;
        }
    }
    for(bool average : {false,true})
    for(unsigned mode=0;mode<5;++mode)
    {
        using namespace regression::primitive;
        const char* label=mode==0 ? "Capsule-box" : mode==1 ? "Capsule-hull" :
                          mode==2 ? "Sphere-hull" : mode==3 ? "Box-hull" : "Hull-hull";
        DeviceBuffers io(ctx);
        Case c(mode>=3 ? polyCount : capsuleBoxCount);
        bool seen[5]={};
        for(unsigned step=0;step<capsuleBoxSteps;step++)
        {
            if(step) std::reverse(c.results.begin(),c.results.end());
            if(mode>=3) polyCases(c,step,mode==4);
            else if(mode) roundedHullCases(c,step,mode==2);
            else capsuleBoxCases(c,step);
            if(!step && !mode && !submit(io,c,true,32,6,true)) return false;
            if(!step && mode>=3 && !submit(io,c,true,64,6,true,10)) return false;
            if(!scene.init(c) || !submit(io,c,!step,0,6,true,0,average))
            {
                std::fprintf(stderr,"%s PCM mismatch at step %u\n",label,step);
                return false;
            }
            for(const auto& contact:c.results)
            {
                const unsigned added=unsigned(average && contact.count>1);
                if(contact.count>4+added || (added && contact.count<3)) return false;
                seen[contact.count-added]=true;
            }
        }
        if(!seen[0] || !seen[1] || (mode<2 && (!seen[2] || !seen[3])) ||
           (mode>=3 && (!seen[2] || !seen[4])) || (mode==2 && (seen[2] || seen[3] || seen[4]))) return false;
        std::printf("%s PCM%s: %u pairs, %u points, max abs %.9g\n",label,average ? " + average" : "",total,reported,double(stats.maxAbs));
        stats=ContactStats();
        total=single=dual=touches=patches=types=reported=0;
    }
    for(unsigned fault=0;fault<6;++fault)
    {
        DeviceBuffers io(ctx);
        regression::primitive::Case c(129);
        unsigned status=1;
        if(fault==0) c.pairs.back().shape0=uint32_t(c.shapes.size());
        if(fault==1) c.pairs.back().transform1=uint32_t(c.poses.size());
        if(fault==2) c.shapes.back().material=uint32_t(c.materials.size());
        if(fault==3) { c.shapes.back().type=4; status=2; }
        if(fault==4) { c.poses.back().rotation={}; status=4; }
        if(fault==5) { c.materials[0].dampingMode=4; status=8; }
        if(!submit(io,c,true,status)) return false;
    }
    for(auto n:regression::primitive::sizes)
    {
        DeviceBuffers io(ctx);
        regression::primitive::Case c(n);
        if(!scene.init(c)) return false;
        for(unsigned step=0;step<regression::primitive::steps;++step)
        {
            c.setPoses(step);
            if(!submit(io,c,step==0,0)) return false;
        }
    }
    std::printf("Primitive narrowphase: %u pairs, %u single, %u double, %u touch and %u patch changes, 6 faults, max abs %.9g\n",
                total,single,dual,touches,patches,double(stats.maxAbs));
    std::printf("NP compaction: %u ordered changes matched, %u SDK points, empty and undersized streams checked\n",
                patches+touches,reported);
    std::printf("Scene manager changes: %u active edges added, %u removed, 6 invalid batches rejected\n",
                scene.added,scene.removed);
    return scene.added && scene.removed && reported==single+2*dual && single && dual &&
           single+dual<total && types==4095 && patches && touches && stats.valid && testManagers(pass,ref);
}
