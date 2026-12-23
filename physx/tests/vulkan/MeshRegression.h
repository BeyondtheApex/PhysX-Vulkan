// SPDX-License-Identifier: Apache-2.0
#pragma once

template<class Report=vk::SphereReport>
static bool checkSpherePatches(const vk::SphereManifold* actual,const vk::SphereManifold* expected,unsigned n,
                               const vk::SphereReport* reports,unsigned frame=0,const vk::TgsVector* anchors=nullptr)
{
    const auto* generated=reinterpret_cast<const Report*>(actual+n);
    constexpr bool padded=sizeof(Report)==sizeof(vk::PaddedMeshReport);
    unsigned patches=0,points=0,full=0,iterated=0,touches=0,changes=0,materialsSeen=0;
    float largest=0;
    auto compare=[&](vk::TgsVector a,vk::TgsVector b) {
        const float d=std::max({std::abs(a.x-b.x),std::abs(a.y-b.y),std::abs(a.z-b.z),std::abs(a.w-b.w)});
        largest=std::max(largest,d);
        auto finite=[](vk::TgsVector v) {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
        };
        return finite(a) && finite(b) && d<=8*std::numeric_limits<float>::epsilon();
    };
    for(unsigned i=0;i<n;i++) {
        const auto& a=actual[i];
        const auto& b=expected[i];
        if(a.state!=b.state || a.patchChanged!=b.patchChanged || a.touchChanged!=b.touchChanged ||
           a.contacts!=b.contacts || a.contacts>24) {
            std::fprintf(stderr,"Mesh %u state CUDA %08x %u/%u/%u Vulkan %08x %u/%u/%u\n",
                i,b.state,b.touchChanged,b.patchChanged,b.contacts,a.state,a.touchChanged,a.patchChanged,a.contacts);
            return false;
        }
        if(a.patches>4 || a.patches!=b.patches || std::memcmp(a.counts,b.counts,sizeof(a.counts))) {
            std::fprintf(stderr,"Mesh %u patches: CUDA %u (%u %u %u %u) Vulkan %u (%u %u %u %u)\n",
                i,b.patches,b.counts[0],b.counts[1],b.counts[2],b.counts[3],a.patches,
                a.counts[0],a.counts[1],a.counts[2],a.counts[3]);
            return false;
        }
        patches+=a.patches;
        full+=a.patches==4;
        if(!compare(a.relativePos,b.relativePos) || !compare(a.relativeQ,b.relativeQ)) {
            std::fprintf(stderr,"Mesh %u relative transform mismatch\n",i);
            return false;
        }
        const auto& r=generated[i];
        const auto& e=reports[i];
        touches+=a.touchChanged;
        changes+=a.patchChanged;
        const unsigned reported=a.contacts+(padded ? a.patches : 0);
        for(unsigned j=a.contacts;j<reported;++j) {
            const vk::TgsVector zero={};
            if(std::memcmp(&r.points[j],&zero,sizeof(zero)) || r.forcesAndFaces[j]!=0 ||
               r.forcesAndFaces[reported+j]!=PX_MAX_U32) return false;
        }
        if(std::memcmp(r.forcesAndFaces,e.forcesAndFaces,a.contacts*4) ||
           std::memcmp(r.forcesAndFaces+reported,e.forcesAndFaces+a.contacts,a.contacts*4)) {
            std::fprintf(stderr,"Mesh %u face indices or initial forces differ\n",i);
            return false;
        }
        if(a.patches) {
            PxContactStreamIterator it(reinterpret_cast<const PxU8*>(r.patches),
                reinterpret_cast<const PxU8*>(r.points),r.forcesAndFaces+reported,a.patches,reported);
            unsigned j=0,patch=0;
            while(it.hasNextPatch()) {
                it.nextPatch();
                const unsigned start=j,m0=it.getMaterialIndex0(),m1=it.getMaterialIndex1();
                if(m0>=regression::mesh::materialCount || m1>=regression::mesh::materialCount) return false;
                materialsSeen|=1u<<(m0*regression::mesh::materialCount+m1);
                while(it.hasNextContact()) {
                    if(j>=a.contacts) return false;
                    it.nextContact();
                    const auto x=regression::mesh::pack(it.getContactPoint(),it.getSeparation());
                    const auto y=e.points[j];
                    if(!compare(x,y) || it.getFaceIndex1()!=e.forcesAndFaces[a.contacts+j]) {
                        std::fprintf(stderr,"Mesh %u SDK point %u CUDA %.9g %.9g %.9g %.9g Vulkan %.9g %.9g %.9g %.9g\n",
                            i,j,y.x,y.y,y.z,y.w,x.x,x.y,x.z,x.w);
                        return false;
                    }
                    ++j;
                }
                if(j-start!=a.counts[patch++]) return false;
            }
            if(j!=a.contacts || patch!=a.patches) return false;
            iterated+=j;
        }
        for(unsigned j=0;j<a.patches;j++) {
            PxContactPatch actualPatch,cudaPatch;
            std::memcpy(&actualPatch,r.patches+4*j,sizeof(actualPatch));
            std::memcpy(&cudaPatch,e.patches+4*j,sizeof(cudaPatch));
            if(std::memcmp(&actualPatch.mMassModification,&cudaPatch.mMassModification,sizeof(actualPatch.mMassModification)) ||
               actualPatch.nbContacts!=cudaPatch.nbContacts || actualPatch.startContactIndex!=cudaPatch.startContactIndex ||
               actualPatch.materialFlags!=cudaPatch.materialFlags || actualPatch.internalFlags!=cudaPatch.internalFlags ||
               actualPatch.materialIndex0!=cudaPatch.materialIndex0 || actualPatch.materialIndex1!=cudaPatch.materialIndex1 ||
               !compare(regression::mesh::pack(actualPatch.normal,actualPatch.restitution),regression::mesh::pack(cudaPatch.normal,cudaPatch.restitution)) ||
               !compare({actualPatch.staticFriction,actualPatch.dynamicFriction,actualPatch.damping,0},{cudaPatch.staticFriction,cudaPatch.dynamicFriction,cudaPatch.damping,0})) {
                std::fprintf(stderr,"Mesh %u SDK patch %u CUDA materials %u/%u flags %u/%u Vulkan %u/%u flags %u/%u\n",
                    i,j,cudaPatch.materialIndex0,cudaPatch.materialIndex1,cudaPatch.materialFlags,cudaPatch.internalFlags,
                    actualPatch.materialIndex0,actualPatch.materialIndex1,actualPatch.materialFlags,actualPatch.internalFlags);
                return false;
            }
            if(!a.counts[j] || a.counts[j]>6) return false;
            points+=a.counts[j];
            for(unsigned l=0;l<a.counts[j];l++) {
                const auto& x=a.points[j*6+l];
                const auto& y=b.points[j*6+l];
                if(anchors && !compare((reinterpret_cast<const vk::TgsVector*>(actual)-24*n)[24*i+j*6+l],
                                       anchors[24*i+j*6+l])) {
                    std::fprintf(stderr,"Mesh %u patch %u local point %u differs\n",i,j,l);
                    return false;
                }
                if(x.face!=y.face || !compare(x.normalDepth,y.normalDepth) ||
                   !compare({x.x,x.y,x.z,0},{y.x,y.y,y.z,0})) {
                    std::fprintf(stderr,"Mesh %u patch %u point %u: CUDA face %u depth %.9g B(%.9g %.9g %.9g) "
                        "Vulkan face %u depth %.9g B(%.9g %.9g %.9g), max %.9g\n",
                        i,j,l,y.face,y.normalDepth.w,y.x,y.y,y.z,x.face,x.normalDepth.w,x.x,x.y,x.z,largest);
                    return false;
                }
            }
        }
    }
    if(points!=iterated) return false;
    if(frame) std::printf("Mesh history %u: %u patches, %u points, %u touch and %u patch changes, max abs %.9g\n",
                          frame,patches,points,touches,changes,largest);
    else if(anchors) {
        if(n>=regression::mesh::queryCount(true)) {
            std::printf("Extended manifolds: %u patches, %u points, %u four-patch pairs, max abs %.9g\n",
                        patches,points,full,largest);
            if(!full || points<=patches || !touches || !changes || materialsSeen!=0x1ffffffu) return false;
        }
    }
    else if(n==regression::mesh::queryCount(true) || n==regression::mesh::fieldQueries) {
        std::printf("Mesh manifolds: %u patches, %u points, %u four-patch pairs, max abs %.9g\n",
                    patches,points,full,largest);
        if(!full || points<=patches || !touches || !changes || materialsSeen!=0x1ffffffu) return false;
    }
    return true;
}

static bool replaySphereHistory(vk::MeshMidphase& pass,DeviceBuffers& io,const vk::MeshStream& first,
                                std::istream& ref,const unsigned* bases)
{
    namespace test=regression::mesh;
    auto* d=io.device;
    auto* h=io.host;
    const auto cmd=pass.cmd;
    const unsigned n=first.pairs,capacity=first.capacity*2;
    vk::MeshHistory prior=first.history();
    std::vector<vk::MeshQuery> data(n);
    std::vector<int> lengths(n);
    std::vector<vk::SphereManifold> oracle(n),expected(n);
    std::vector<vk::SphereReport> reports(n),ordered(n);
    unsigned cached=0,rebuilt=0;
    for(unsigned f=1;f<=test::historyFrames;f++) {
        if(!ref.read(reinterpret_cast<char*>(lengths.data()),n*sizeof(lengths[0])) ||
           !ref.read(reinterpret_cast<char*>(oracle.data()),n*sizeof(oracle[0])) ||
           !ref.read(reinterpret_cast<char*>(reports.data()),n*sizeof(reports[0]))) return false;
        // Translation equality then nextafter, quaternion equality then
        // nextafter, sign reversal, and projection loss despite valid pose.
        if((f==2 && lengths[24]!=-1) || (f==3 && lengths[24]<=0) ||
           (f==5 && (lengths[0]!=-1 || lengths[1]<=0)) || (f==6 && lengths[0]<=0) ||
           (f==8 && (lengths[1]!=-1 || lengths[24]!=0)) || (f==9 && lengths[1]<=0)) return false;
        unsigned required=0;
        for(unsigned i=0;i<n;i++) {
            const unsigned slot=test::dispatchSlot(i,f);
            data[slot]=test::movingSphere(i,f);
            data[slot].meshBase=bases[test::meshIndex(i)];
            expected[slot]=oracle[i];
            ordered[slot]=reports[i];
            if(lengths[i]<-1 || lengths[i]>int(capacity)) return false;
            if(lengths[i]==-1) cached++;
            else { rebuilt++; required+=unsigned(lengths[i]); }
        }
        if(required>capacity) return false;
        if(f==1) {
            // A cache-only dispatch needs no triangle workspace. Keep the
            // previous output resident and verify that zero indirect work
            // still refreshes all the contact depths.
            constexpr unsigned subset=3;
            std::vector<vk::MeshQuery> reused(n);
            for(unsigned i=0;i<subset;i++) {
                if(lengths[i]!=-1) return false;
                reused[i]=data[test::dispatchSlot(i,f)];
            }
            vk::MeshStream only={d[0],d[1],d[2],d[8],first.records,subset,0,true,1.f,prior,d+4,test::materialCount};
            if(!pass.begin() || !io.upload(cmd,1,reused.data(),n*sizeof(data[0])) ||
               !io.upload(cmd,8,nullptr,size_t(only.candidateBytes())) || !pass.record(cmd,only)) return false;
            barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
            io.download(cmd,2,2);
            io.download(cmd,8,8);
            barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
            if(!pass.finish()) return false;
            const auto& st=*static_cast<const vk::MeshStatus*>(h[2].mapped);
            const auto* ranges=reinterpret_cast<const vk::MeshRange*>(&st+1);
            if(st.error || st.requiredLo || st.requiredHi || st.groupsX || st.groupsY ||
               !checkSpherePatches(static_cast<const vk::SphereManifold*>(h[8].mapped),oracle.data(),subset,reports.data()))
                return false;
            for(unsigned i=0;i<subset;i++) if(ranges[i].reusedSlot!=i+1) return false;
        }
        const unsigned out=5+(f%2);
        vk::MeshStream s={d[0],d[1],d[7],d[out],first.records,n,capacity,true,1.f,prior,d+4,test::materialCount};
        const size_t size=size_t(s.candidateBytes());
        std::vector<unsigned char> before(size,0xcd);
        if(f>2) std::memcpy(before.data(),h[out].mapped,size);
        auto submit=[&](unsigned error,bool upload) {
            if(!pass.begin()) return false;
            if(!d[7].handle && !io.upload(cmd,7,nullptr,size_t(s.scratchBytes()),true)) return false;
            if(!d[out].handle && !io.upload(cmd,out,before.data(),size)) return false;
            if(upload && !io.upload(cmd,1,data.data(),data.size()*sizeof(data[0]))) return false;
            if(f==1) {
                auto bad=s;
                bad.previous.buffer=&s.candidates;
                if(pass.record(cmd,bad)) return false;
                bad.previous=prior;
                bad.previous.offset+=4;
                if(pass.record(cmd,bad)) return false;
                bad.previous.offset=prior.offset;
                ++bad.previous.reportStride;
                if(pass.record(cmd,bad)) return false;
                bad.previous=prior;
                ++bad.previous.pairs;
                if(pass.record(cmd,bad)) return false;
            }
            if(!pass.record(cmd,s)) return false;
            barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT);
            io.download(cmd,7,7);
            io.download(cmd,out,out);
            barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
            if(!pass.finish()) return false;
            const auto& st=*static_cast<const vk::MeshStatus*>(h[7].mapped);
            if(st.error!=error || st.requiredHi || (error==4 && st.requiredLo!=required)) {
                std::fprintf(stderr,"Mesh history %u: error %u expected %u, total %u expected %u\n",
                             f,st.error,error,st.requiredLo,required);
                return false;
            }
            if(error) return checkBytes(h[out].mapped,before.data(),size,"Rejected mesh history");
            const auto* ranges=reinterpret_cast<const vk::MeshRange*>(&st+1);
            const auto* output=reinterpret_cast<const vk::SphereManifold*>(
                static_cast<const unsigned char*>(h[out].mapped)+s.history().offset);
            unsigned offset=0;
            for(unsigned slot=0;slot<n;slot++) {
                const auto& q=data[slot];
                const auto r=ranges[slot];
                const int count=lengths[q.manager];
                if(r.count!=unsigned(std::max(count,0)) || r.offset!=offset || r.high ||
                   r.reusedSlot!=(count==-1 ? q.cacheSlot : 0) || output[slot].manager!=q.manager ||
                   output[slot].meshBase!=q.meshBase || output[slot].radius!=q.shapePos.w) {
                    std::fprintf(stderr,"Mesh history %u manager %u: CUDA %d, Vulkan %u reused slot %u\n",
                                 f,q.manager,count,r.count,r.reusedSlot);
                    return false;
                }
                offset+=r.count;
            }
            return offset==required && st.requiredLo==required && checkSpherePatches(output,expected.data(),n,ordered.data(),f);
        };
        if(f==1) {
            const auto slot=data[0].cacheSlot;
            data[0].cacheSlot=n+1;
            if(!submit(1,true)) return false;
            data[0].cacheSlot=slot%n+1;
            if(!submit(8,true)) return false;
            data[0].cacheSlot=slot;
            data[0].previousBasePlusOne=data[0].meshBase+2;
            if(!submit(8,true)) return false;
            data[0].previousBasePlusOne=0;
        }
        if(required) {
            s.capacity=required-1;
            if(!submit(4,true)) return false;
            s.capacity=capacity;
        }
        if(!submit(0,!required)) return false;
        prior=s.history();
    }
    std::printf("Mesh history: %u cached, %u rebuilt, permuted slots and retry verified\n",cached,rebuilt);
    return cached && rebuilt;
}

static bool checkFieldResidency(vk::Context& ctx,vk::MeshMidphase& pass,PxHeightField& hf)
{
    namespace test=regression::mesh;
    auto* mesh=test::cook(0);
    if(!mesh) return false;
    const unsigned refs=hf.getReferenceCount(),other=mesh->getReferenceCount();
    auto check=[&]() {
        vk::SceneMeshes cache(ctx);
        Inputs read(ctx);
        vk::TriangleMeshes initial;
        unsigned start=0,base=0;
        if(!initial.append(*mesh,base) || !initial.append(hf,start)) return false;
        const VkDeviceSize total=initial.size()*sizeof(vk::MeshRecord);
        const VkDeviceSize meshBytes=start*sizeof(vk::MeshRecord),fieldBytes=total-meshBytes;
        const VkDeviceSize samples=sizeof(PxHeightFieldSample)*test::fieldRows*test::fieldCols;
        if(!read.v.create(ctx,total,true)) return false;
        unsigned steps=0;
        auto verify=[&](bool hasMesh,bool hasField,bool meshFirst) {
            vk::TriangleMeshes expected;
            unsigned m=0,h=0;
            if(hasMesh && meshFirst && !expected.append(*mesh,m)) return false;
            if(hasField && !expected.append(hf,h)) return false;
            if(hasMesh && !meshFirst && !expected.append(*mesh,m)) return false;
            if((hasField && cache.base(&hf)!=h) || (hasMesh && cache.base(mesh)!=m) ||
               cache.size()!=expected.size() || cache.buffer().mapped || cache.publish() ||
               !pass.begin() || !cache.record(pass.cmd) || cache.record(pass.cmd)) return false;
            const VkBufferCopy copy={0,0,VkDeviceSize(expected.size())*sizeof(vk::MeshRecord)};
            vkCmdCopyBuffer(pass.cmd,cache.buffer().handle,read.v.handle,1,&copy);
            VkMemoryBarrier b={};
            b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                                 0,1,&b,0,nullptr,0,nullptr);
            if(!pass.finish() || !cache.publish() || cache.publish()) return false;
            if(std::memcmp(read.v.mapped,expected.data(),size_t(copy.size)) ||
               hf.getReferenceCount()!=refs+unsigned(hasField) || mesh->getReferenceCount()!=other+unsigned(hasMesh)) {
                std::fprintf(stderr,"Resident geometry mismatch at step %u\n",steps);
                return false;
            }
            ++steps;
            return true;
        };
        cache.begin();
        if(!cache.collect(mesh) || !cache.collect(&hf) || !cache.collect(&hf) || !cache.prepare() ||
           cache.uploadBytes()!=total || cache.migrationBytes() || !verify(true,true,true)) return false;
        cache.begin();
        if(!cache.collect(&hf) || !cache.collect(mesh) || !cache.prepare() || cache.uploadBytes() ||
           cache.migrationBytes() || cache.previous(&hf)!=start || !verify(true,true,true)) return false;
        PxHeightFieldSample edit[4]={};
        edit[0].height=-119;
        edit[0].setTessFlag();
        PxHeightFieldDesc grid;
        grid.nbRows=grid.nbColumns=2;
        grid.samples.data=edit;
        grid.samples.stride=sizeof(edit[0]);
        if(!hf.modifySamples(0,0,grid,true)) return false;
        cache.begin();
        if(!cache.collect(&hf) || !cache.collect(mesh) || !cache.prepare() || cache.migrationBytes() ||
           cache.previous(&hf)!=PX_MAX_U32 || cache.previous(mesh)!=cache.base(mesh) ||
           cache.uploadBytes()!=samples || !verify(true,true,true)) return false;
        const auto* saved=reinterpret_cast<const PxHeightFieldSample*>(
            static_cast<const vk::MeshRecord*>(read.v.mapped)+start+1);
        if(saved[0].height!=-119 || !saved[0].tessFlag()) return false;
        // Remove the leading mesh. Move the latest field directly on the device.
        cache.begin();
        if(!cache.collect(&hf) || !cache.prepare() || cache.previous(&hf)!=start || cache.uploadBytes() ||
           cache.migrationBytes()!=fieldBytes || !verify(false,true,false)) return false;
        // Include both kinds of host upload in one batch without replacing
        // the field header, then exercise moving a retained BV32 pack.
        edit[0].height=183;
        if(!hf.modifySamples(0,0,grid,true)) return false;
        cache.begin();
        if(!cache.collect(mesh) || !cache.collect(&hf) || !cache.prepare() ||
           cache.uploadBytes()!=meshBytes+samples || !verify(true,true,false)) return false;
        cache.begin();
        if(!cache.collect(mesh) || !cache.prepare() || cache.uploadBytes() ||
           cache.migrationBytes()!=meshBytes || !verify(true,false,true)) return false;
        cache.begin();
        if(!cache.collect(mesh) || !cache.collect(&hf) || !cache.prepare() ||
           cache.uploadBytes()!=fieldBytes || !verify(true,true,true)) return false;
        edit[0].height=-289;
        if(!hf.modifySamples(0,0,grid,true)) return false;
        cache.begin();
        if(!cache.collect(&hf) || !cache.prepare() || cache.previous(&hf)!=PX_MAX_U32 ||
           cache.uploadBytes()!=samples || cache.migrationBytes()!=fieldBytes ||
           !verify(false,true,false)) return false;
        cache.begin();
        return steps==8 && cache.prepare() && !cache.uploadBytes() && !cache.size() && cache.publish() &&
               !cache.buffer().handle && hf.getReferenceCount()==refs && mesh->getReferenceCount()==other;
    };
    const bool ok=check();
    mesh->release();
    if(ok) std::puts("Heightfield residency: 8 device snapshots, BV32 relocation, simultaneous edits and release verified");
    return ok;
}

bool runMeshes(vk::Context& ctx,std::istream& ref,regression::mesh::Kind kind,bool field=false)
{
    using regression::mesh::Kind;
    const bool withContacts=kind!=Kind::Candidates,withAnchors=kind>=Kind::Capsule,polytopes=kind>=Kind::Box;
    const unsigned stride=polytopes ? 5u : 2u;
    namespace test=regression::mesh;
    const unsigned queries=field ? test::fieldQueries : test::queryCount(withContacts);
    vk::MeshMidphase pass(ctx);
    if(!pass.init()) return false;
    vk::TriangleMeshes geometry;
    unsigned bases[4]={};
    if(field) {
        auto* hf=test::cookField();
        if(!hf) return false;
        const bool ok=geometry.append(*hf,bases[0]) && checkFieldResidency(ctx,pass,*hf);
        hf->release();
        if(!ok) return false;
    }
    else for(unsigned i=0;i<(withContacts ? 4u : 3u);i++) {
        auto* mesh=test::cook(i);
        if(!mesh) return false;
        const bool ok=geometry.append(*mesh,bases[i]);
        mesh->release();
        if(!ok) {
            std::fprintf(stderr,"BV32 packing failed at mesh %u\n",i);
            return false;
        }
    }
    unsigned hullBase=0;
    auto* prism=kind==Kind::Hull ? test::cookPrism() : nullptr;
    if(kind==Kind::Hull && (!prism || !geometry.append(*prism,hullBase))) return false;
    unsigned dummy=0,records=geometry.size();
    auto* noGpu=test::cook(0,false);
    if(!noGpu) return false;
    const bool accepted=geometry.append(*noGpu,dummy);
    noGpu->release();
    if(accepted || geometry.size()!=records) return false;
    std::vector<vk::MeshQuery> data;
    for(unsigned i=0;i<queries;i++) {
        auto q=prism ? test::prismQuery(i,field,*prism) : polytopes ? test::boxQuery(i,field) : withAnchors ? test::capsuleQuery(i,field) : field ? test::fieldQuery(i) : test::query(i,withContacts);
        if(prism) q.hull=hullBase+1;
        q.meshBase=bases[field ? 0 : test::meshIndex(i)];
        data.push_back(q);
    }
    if(prism) prism->release();
    unsigned total=0;
    if(!ref.read(reinterpret_cast<char*>(&total),4) || !total || total>1000000) return false;
    std::vector<vk::MeshCandidate> expected(total);
    if(!ref.read(reinterpret_cast<char*>(expected.data()),total*sizeof(expected[0]))) return false;
    std::vector<vk::SphereTriangle> reference(withContacts ? total : 0);
    if(withContacts && !ref.read(reinterpret_cast<char*>(reference.data()),total*sizeof(reference[0]))) return false;
    std::vector<vk::SphereManifold> patches(withContacts ? queries : 0);
    if(withContacts && !ref.read(reinterpret_cast<char*>(patches.data()),patches.size()*sizeof(patches[0]))) return false;
    std::vector<vk::SphereReport> reports(withContacts ? queries : 0);
    if(withContacts && !ref.read(reinterpret_cast<char*>(reports.data()),reports.size()*sizeof(reports[0]))) return false;
    std::vector<vk::TgsVector> raw(withAnchors ? stride*total : 0),anchors(withAnchors ? 24*queries : 0);
    if(withAnchors && (!ref.read(reinterpret_cast<char*>(raw.data()),raw.size()*sizeof(raw[0])) ||
                    !ref.read(reinterpret_cast<char*>(anchors.data()),anchors.size()*sizeof(anchors[0])))) return false;
    DeviceBuffers io(ctx);
    auto* d=io.device;
    auto* h=io.host;
    const auto cmd=pass.cmd;
    vk::MeshStream s={d[0],d[1],d[2],d[3],records,queries,total,withContacts};
    s.withAnchors=withAnchors;
    s.polytopes=polytopes;
    if(withContacts) { s.materials=d+4; s.materialCount=test::materialCount; }
    std::vector<unsigned char> initial(size_t(s.candidateBytes())+sizeof(expected[0]),0xcd);
    auto submit=[&](unsigned error,bool first,bool resetQueries) {
        const unsigned required=unsigned(std::lower_bound(expected.begin(),expected.end(),s.pairs,
            [](const vk::MeshCandidate& hit,unsigned count) { return hit.manager<count; })-expected.begin());
        if(!pass.begin()) return false;
        if(first && withContacts && !io.upload(cmd,4,test::materials,sizeof(test::materials))) return false;
        if(first && (!io.upload(cmd,0,geometry.data(),records*16) ||
                     !io.upload(cmd,2,nullptr,size_t(s.scratchBytes()),withContacts) ||
                     !io.upload(cmd,3,initial.data(),initial.size()))) return false;
        if(resetQueries && !io.upload(cmd,1,data.data(),data.size()*sizeof(data[0]))) return false;
        if(first) {
            auto bad=s;
            ++bad.records;
            if(pass.record(cmd,bad)) return false;
            bad.records=records;
            bad.capacity=total+2;
            if(pass.record(cmd,bad)) return false;
            vk::MeshStream alias={d[0],d[1],d[2],d[2],records,queries,0};
            if(pass.record(cmd,alias)) return false;
            if(withContacts) {
                bad.capacity=total;
                if(!s.averagePoint) {
                    bad.averagePoint=true;
                    if(pass.record(cmd,bad)) return false;
                    bad.averagePoint=false;
                }
                if(polytopes) {
                    bad.withAnchors=false;
                    if(pass.record(cmd,bad)) return false;
                    bad.withAnchors=true;
                }
                bad.toleranceLength=0;
                if(pass.record(cmd,bad)) return false;
                bad.toleranceLength=1.f;
                ++bad.materialCount;
                if(pass.record(cmd,bad)) return false;
                vk::MeshStream noIndirect={d[0],d[1],h[2],d[3],records,queries,total,true};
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
            if(!field && i>=test::gridQueries && k-start!=test::layers[i-test::gridQueries]) return false;
            if(start==k) empty++;
            if(ranges[i].count!=k-start || ranges[i].offset!=start || ranges[i].high || ranges[i].reusedSlot)
                return false;
        }
        if(k!=required || std::memcmp(hits+k,initial.data(),(total-k)*sizeof(*hits))) return false;
        const auto* results=reinterpret_cast<const vk::SphereTriangle*>(hits+total);
        const size_t used=size_t(s.candidateBytes());
        if(std::memcmp(static_cast<const unsigned char*>(h[3].mapped)+used,initial.data(),initial.size()-used))
            return false;
        if(withContacts) {
            if(std::memcmp(results+k,initial.data(),(total-k)*sizeof(*results))) return false;
            const auto* local=reinterpret_cast<const vk::TgsVector*>(results+total);
            constexpr float limit=8*std::numeric_limits<float>::epsilon();
            unsigned contacts=0,deferred=0,edges=0,errors=0,kept=0;
            float maxNormal=0,maxDepth=0,maxLocal=0;
            unsigned doubles=0;
            bool zeroDepth=false,atLimit=false,inside=false;
            for(unsigned j=0;j<k;j++) {
                const auto& a=results[j];
                const auto& b=reference[j];
                const auto u=a.normalDepth,v=b.normalDepth;
                const float dn=std::max({std::abs(u.x-v.x),std::abs(u.y-v.y),std::abs(u.z-v.z)});
                const float dd=std::abs(u.w-v.w);
                maxNormal=std::max(maxNormal,dn);
                maxDepth=std::max(maxDepth,dd);
                const unsigned count=(b.index>>27)&15u;
                doubles+=count==2;
                if(withAnchors && a.index==b.index) for(unsigned l=0;l<count;l++) {
                    const auto x=local[stride*j+l],y=raw[stride*j+l];
                    const float delta=std::max({std::abs(x.x-y.x),std::abs(x.y-y.y),std::abs(x.z-y.z),std::abs(x.w-y.w)});
                    maxLocal=std::max(maxLocal,delta);
                    if(!std::isfinite(x.x+x.y+x.z+x.w) || delta>limit) {
                        if(++errors<=5) std::fprintf(stderr,"Mesh %u triangle %u point %u CUDA %.9g %.9g %.9g %.9g Vulkan %.9g %.9g %.9g %.9g\n",
                            hits[j].manager,hits[j].triangle,l,y.x,y.y,y.z,y.w,x.x,x.y,x.z,x.w);
                    }
                }
                if(a.index!=b.index || a.searchKey!=b.searchKey || ((count || !withAnchors) && a.deferredFeature!=b.deferredFeature) ||
                   a.filteredIndex!=b.filteredIndex || !std::isfinite(u.x) || !std::isfinite(u.y) || !std::isfinite(u.z) || !std::isfinite(u.w) || dn>limit ||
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
                if(!withAnchors && !field && (hits[j].query==48 || hits[j].query==96) && (a.index>>27)) return false;
                kept+=(a.filteredIndex>>27)&15u;
                contacts+=(a.index>>27)&15u;
                deferred+=a.index>>31;
                edges+=a.deferredFeature>>31;
            }
            if(withAnchors && !polytopes && !field && s.pairs==queries) {
                for(unsigned j=0;j<k;j++)
                    if(hits[j].query>=test::gridQueries && ((results[j].filteredIndex>>27)&15)!=2) return false;
            }
            if(errors || s.pairs==queries)
                std::printf("%s: %u doubles, max local %.9g, %u contacts, %u deferred (%u edges), %u kept, %u mismatches, max |dN| %.9g |dD| %.9g\n",
                            kind==Kind::Hull ? "Hulls" : polytopes ? "Boxes" : withAnchors ? "Capsules" : "Mesh spheres",doubles,maxLocal,contacts,deferred,edges,kept,errors,maxNormal,maxDepth);
            if(errors || (withAnchors && s.pairs==queries && (!doubles || !kept))) return false;
            const auto* pcm=static_cast<const unsigned char*>(h[3].mapped)+s.history().offset;
            const auto check=s.averagePoint ? checkSpherePatches<vk::PaddedMeshReport> : checkSpherePatches<>;
            if(s.pairs && !check(reinterpret_cast<const vk::SphereManifold*>(pcm),patches.data(),
                        s.pairs,reports.data(),0,withAnchors ? anchors.data() : nullptr)) return false;
            if(!withAnchors && !field && s.pairs==queries && (!zeroDepth || !atLimit || !inside)) {
                std::fprintf(stderr,"Mesh boundary coverage: zero %d exact %d inside %d\n",zeroDepth,atLimit,inside);
                return false;
            }
            if(!withAnchors && (s.pairs==queries && (!edges || edges>=deferred || deferred>=contacts || !kept || kept>=contacts))) return false;
        }
        if(s.pairs==queries) {
            if(!empty) return false;
            std::printf("%s Vulkan: %u queries, %u empty, %u ordered triangles, exact face/material/remap\n",
                        field ? "Heightfield" : "BV32",s.pairs,empty,total);
        }
        return true;
    };
    const auto last=data.back();
    data.back().scale.y=0;
    if(!submit(1,true,true)) return false;
    if(field) {
        data.back()=last;
        data.back().scale.x=-last.scale.x;
        if(!submit(1,false,true)) return false;
        data.back()=last;
        // Header dimensions still describe the original field or hull. A
        // truncated final block must fail before any candidate publication.
        --s.records;
        if(!submit(2,false,true)) return false;
        ++s.records;
    }
    if(withContacts) {
        data.back()=last;
        data.back().shapePos.w=0;
        if(!submit(1,false,true)) return false;
        data.back()=last;
        data.back().meshMaterial=test::materialCount;
        if(!submit(16,false,true)) return false;
    }
    if(withContacts) {
        data.back()=last;
        data.back().meshPos.w=withAnchors ? -0.5f : 0.5f;
        if(!submit(1,false,true)) return false;
    }
    data.back()=last;
    if(polytopes) {
        data.back().polyScale[1]=0;
        if(!submit(1,false,true)) return false;
        data.back()=last;
        data.back().polyRotation={};
        if(!submit(1,false,true)) return false;
        data.back()=last;
        data.back().hull=records+1;
        if(!submit(2,false,true)) return false;
        data.back()=last;
    }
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
    s.pairs=queries;
    if(!submit(0,false,false)) return false;
    // Repeat in place and verify the exact same stream and ranks.
    if(!submit(0,false,false)) return false;
    if(!withContacts) return true;
    // Reuse the same unpadded CUDA patch, point and face oracle. Padding
    // must change only the manager count, public offsets and reserved tail.
    s.averagePoint=true;
    d[3].destroy(ctx.device);
    h[3].destroy(ctx.device);
    initial.resize(size_t(s.candidateBytes())+sizeof(expected[0]),0xcd);
    if(!submit(0,true,true)) return false;
    return withAnchors || field || replaySphereHistory(pass,io,s,ref,bases);
}
