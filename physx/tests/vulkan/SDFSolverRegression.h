// SPDX-License-Identifier: Apache-2.0
// Feed the SDK stream to both solvers. The control uses ordinary prefilled
// manifolds independently assembled from the CUDA-checked contact records.
// Compare the complete solver result, including the second frame's history.
struct SdfSolve
{
    regression::sdf::ContactReplay& world;
    vk::TgsBodies pass;
    unsigned managers,patches,points;
    const vk::SdfLocation* locations;
    const PxContactPatch* headers;
    const PxContact* contacts;
    explicit SdfSolve(regression::sdf::ContactReplay& w)
        :world(w),pass(w.pass.ctx),managers(w.status().published),patches(w.status().requiredPatches),
         points(w.status().requiredPoints)
    {
        const auto* data=static_cast<const PxU8*>(w.output.mapped);
        locations=reinterpret_cast<const vk::SdfLocation*>(data+w.pass.locationOffset());
        headers=reinterpret_cast<const PxContactPatch*>(data+w.pass.patchOffset());
        contacts=reinterpret_cast<const PxContact*>(data+w.pass.pointOffset());
    }

    bool run(bool dynamic,bool pgs,bool gather,unsigned fault,std::vector<char> (&control)[2],
             bool subset=false,bool resting=false)
    {
        constexpr auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,copy=VK_PIPELINE_STAGE_TRANSFER_BIT;
        constexpr unsigned forceBase=3,firstPoint=2;
        const unsigned entries=patches+1,forces=forceBase+points,reportCount=entries+2;
        regression::FrameCase c(managers,1,false,false,true);
        auto step=c.accelerationStep;
        if(pgs) step.w=1.f/c.invDt;
        auto& p=c.p;
        vk::TgsPartitionPlan plan;
        if(dynamic)
        {
            unsigned counts[128]={},width=0;
            for(unsigned i=0;i<managers;++i)
            {
                width=PxMax(width,locations[i].patches);
                for(unsigned j=0;j<locations[i].patches;++j) ++counts[j];
            }
            if(!plan.build(counts,width,32)) return false;
            p.slabs=plan.slabs();
            while(p.lanes<p.slabs) p.lanes*=2;
            p.averageBase=192*plan.batches();
            p.outputBase=p.averageBase+96*((p.bodies*p.slabs+31)/32);
            c.refs.resize(p.bodies*p.slabs);
            c.velocities.resize(p.outputBase+3*(p.bodies+p.start+p.articulations));
        }
        else plan.staticOnly();
        const vk::AverageParams layout={p.bodies,p.start,p.articulations,p.slabs,p.averageBase,p.outputBase,p.lanes};
        DeviceBuffers buf(pass.ctx),extra(pass.ctx);
        auto* d=buf.device;
        auto* h=buf.host;
        // The fast stress bodies may break every friction anchor. In an
        // additional trial keep one single-point pair exactly at rest.
        constexpr unsigned fixedPair=6;
        if(resting)
        {
            if(fixedPair>=managers || locations[fixedPair].points!=1) return false;
            for(unsigned j=0;j<2;++j)
            {
                auto& sim=c.sims[c.slots[p.start+2*fixedPair+j].node];
                sim.linearMass.x=sim.linearMass.y=sim.linearMass.z=0;
                sim.angularClamp.x=sim.angularClamp.y=sim.angularClamp.z=0;
                sim.disableGravity=1;
            }
        }
        const auto scene=c.scene();
        vk::ContactStream stream={d[5],entries*12,plan.partitions(),plan.ends(),dynamic ? 1u : entries,3};
        const auto lanes=unsigned(stream.patches(layout));
        std::vector<unsigned> previous(patches);
        const auto historyBytes=lanes*sizeof(vk::TgsFrictionCache);
        std::vector<char> cache(historyBytes*2+((forces+reportCount*13+3)&~3u)*4);
        const size_t rowBytes=lanes*sizeof(vk::TgsContactPatch)+stream.rows*sizeof(vk::TgsContactRow);
        std::vector<char> rows(rowBytes);
        vk::FrameStream frame={d[8],d[6],unsigned(c.nodes.size()),1.f/c.invDt,false,false};
        frame.pgs=pgs;
        vk::SdfSolverRange range={world.pass,patches,points,1,patches,firstPoint,forceBase};
        // Leave a complete manager in the separately supplied tail, as
        // happens after contact modification. Its forces belong to the caller.
        unsigned skip=0,protectedPoints=0;
        if(subset)
        {
            for(unsigned i=0;i<managers && !skip;++i)
            {
                skip=locations[i].patches;
                protectedPoints=locations[i].points;
            }
            if(!skip || skip>=patches) return false;
            range.count-=skip;
        }
        vk::PrimitiveRange primitive={extra.device[0],extra.device[1],1,0,1,0};
        vk::PrimitiveContact floor={};
        floor.count=1;
        floor.points[0]={0,0,0,-0.125f};
        floor.normalRestitution={0,1,0,0};
        floor.staticFriction=0.5f;
        floor.dynamicFriction=0.25f;
        const unsigned ok=0;
        unsigned loaded=0,anchors=0,reused=0;
        for(unsigned iteration=0;iteration<2;++iteration)
        {
            c.manifolds.assign(entries,{});
            c.points.assign(firstPoint+6*patches,{});
            c.indices.clear();
            unsigned occupied[128]={};
            auto& other=c.manifolds[0];
            other.bodyA=p.start+1;
            other.partition=PX_MAX_U32;
            other.scales={1,1,1,1};
            other.patchIndex=1;
            if(subset)
            {
                other.count=1;
                other.normalRestitution=floor.normalRestitution;
                other.material={0,floor.staticFriction,floor.dynamicFriction,0};
                c.points[0]={floor.points[0],{0,0,0,PX_MAX_F32}};
            }
            for(unsigned i=0;i<managers;++i)
            {
                const auto& loc=locations[i];
                const unsigned old=unsigned(c.indices.size());
                // Solve the manager in reverse patch order, independent of
                // the physical storage order of the input and solver lanes.
                for(unsigned j=0;j<loc.patches;++j)
                {
                    const unsigned key=loc.patch+j,index=patches-key;
                    auto& m=c.manifolds[index];
                    m.bodyA=p.start+2*i;
                    m.bodyB=i%3;
                    m.partition=PX_MAX_U32;
                    m.entry=loc.patches-1-j;
                    if(dynamic)
                    {
                        m.bodyB=m.bodyA+1;
                        m.partition=m.entry;
                        m.entry=occupied[m.partition]++;
                    }
                    m.scales={1,1,1,1};
                    m.material.x=resting && i==fixedPair ? contacts[loc.firstPoint].separation : 0.0009765625f;
                    m.flags=i%2 ? 1 : 0;
                    m.torsionRadius=0.125f;
                    m.minRadius=0.03125f;
                    m.patchIndex=key+2;
                    m.firstPrevious=old;
                    m.previousCount=iteration ? loc.patches : 0;
                    c.indices.push_back(previous[key]);
                    vk::SdfSolverRange::route(m,loc,i,j);
                    if(gather && key>=skip) continue;
                    const auto& patch=headers[key];
                    const auto& n=patch.normal;
                    m.flags|=(patch.materialFlags&1 ? 8u : 0u)|(patch.materialFlags&16u);
                    m.count=patch.nbContacts;
                    m.firstPoint=firstPoint+6*(index-1);
                    m.normalRestitution={n.x,n.y,n.z,patch.restitution};
                    m.material={m.material.x,patch.staticFriction,patch.dynamicFriction,patch.damping};
                    const unsigned from=loc.firstPoint+patch.startContactIndex;
                    m.writeback=forceBase+from;
                    for(unsigned k=0;k<m.count;++k)
                    {
                        const auto& a=contacts[from+k];
                        c.points[m.firstPoint+k]={{a.contact.x,a.contact.y,a.contact.z,a.separation},
                                                  {0,0,0,PX_MAX_F32}};
                    }
                }
            }
            if(fault==1) c.manifolds[1].outB^=1;
            if(fault==2) c.manifolds[1]=c.manifolds[2];
            if(fault==3) ++c.manifolds[1].count;
            if(fault==4)
            {
                // Remove just the last patch of a 128-patch manager.
                ++range.first;
                --range.count;
                c.manifolds[1].count=0;
            }
            const auto geometry=c.packSource();
            vk::PrepStream prep={d[6],d[7],unsigned(c.points.size()),unsigned(c.indices.size()),0,iteration*lanes,lanes,
                                 forces,reportCount,frame.dt,1.f/step.w,c.bounce,c.offset,c.correlation,c.bias,&plan,&primitive};
            if(gather) prep.sdf=&range;
            if(subset) prep.primitives=nullptr;
            auto cmd=pass.cmd;
            if(!pass.begin()) return false;
            barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,copy|compute,
                    VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
            if(subset && !iteration)
            {
                vkCmdFillBuffer(cmd,world.pass.result().handle,world.pass.forceOffset(),protectedPoints*4,0x3f000000u);
                barrier(cmd,copy,VK_ACCESS_TRANSFER_WRITE_BIT,compute,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
            }
            if(iteration)
            {
                const VkBufferCopy rotate={historyBytes,0,historyBytes};
                vkCmdCopyBuffer(cmd,d[7].handle,d[7].handle,1,&rotate);
                barrier(cmd,copy,VK_ACCESS_TRANSFER_READ_BIT,copy,VK_ACCESS_TRANSFER_WRITE_BIT);
                vkCmdFillBuffer(cmd,d[7].handle,historyBytes,cache.size()-historyBytes,0);
            }
            if(!extra.upload(cmd,0,&floor,sizeof(floor)) || !extra.upload(cmd,1,&ok,sizeof(ok)) ||
               !buf.upload(cmd,0,c.velocities.data(),c.velocities.size()*16) ||
               !buf.upload(cmd,1,nullptr,c.refs.size()*4) || !buf.upload(cmd,2,c.active.data(),c.active.size()*4) ||
               !buf.upload(cmd,3,nullptr,c.bodies.size()*sizeof(c.bodies[0])) ||
               !buf.upload(cmd,4,nullptr,pass.statusBytes(layout,&stream,&prep)) ||
               !buf.upload(cmd,5,rows.data(),rowBytes) ||
               !buf.upload(cmd,6,geometry.data(),geometry.size()) ||
               (!iteration && (!buf.upload(cmd,7,cache.data(),cache.size()) || !buf.upload(cmd,8,scene.data(),scene.size()))))
                return false;
            if(!pass.initialize(layout,d[0],d[1],d[2],d[3],d[4],step,c.invDt,&stream,&prep,&frame) ||
               !pass.solveContactIsland(c.positions,c.velocitiesCount,false)) return false;
            barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,copy,VK_ACCESS_TRANSFER_READ_BIT);
            for(unsigned i:{4u,5u,6u,7u,8u}) buf.download(cmd,i,i);
            if(gather && !world.capture(cmd)) return false;
            barrier(cmd,copy,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
            if(!pass.finish()) return false;
            const auto status=*static_cast<const unsigned*>(h[4].mapped);
            if(fault)
            {
                const auto* impulses=reinterpret_cast<const float*>(
                    static_cast<const PxU8*>(world.output.mapped)+world.pass.forceOffset());
                return (status&65536)!=0 && !std::memcmp(h[8].mapped,scene.data(),c.sims.size()*sizeof(c.sims[0])) &&
                       !std::memcmp(h[7].mapped,cache.data(),cache.size()) &&
                       std::all_of(impulses,impulses+points,[](float v) { return v==0; });
            }
            if(status)
            {
                std::fprintf(stderr,"SDF solver status %u PGS %d gather %d step %u\n",status,pgs,gather,iteration);
                return false;
            }
            size_t offset=0;
            for(unsigned i:{5u,6u,7u,8u})
            {
                const auto* bytes=static_cast<const char*>(h[i].mapped);
                if(!gather) control[iteration].insert(control[iteration].end(),bytes,bytes+h[i].size);
                else
                {
                    if(offset+h[i].size>control[iteration].size() ||
                       std::memcmp(control[iteration].data()+offset,bytes,h[i].size))
                    {
                        std::fprintf(stderr,"SDF solver mismatch PGS %d buffer %u step %u\n",pgs,i,iteration);
                        return false;
                    }
                    offset+=h[i].size;
                }
            }
            if(gather && offset!=control[iteration].size()) return false;
            const auto* history=static_cast<const vk::TgsFrictionCache*>(h[7].mapped)+lanes;
            const auto* impulses=reinterpret_cast<const float*>(history+lanes)+forceBase;
            std::fill(previous.begin(),previous.end(),PX_MAX_U32);
            for(unsigned j=0;j<lanes;++j)
            {
                const auto key=history[j].patchIndex;
                if(key<2) continue;
                if(key>=patches+2 || previous[key-2]!=PX_MAX_U32) return false;
                previous[key-2]=j;
                anchors+=history[j].count;
                // A retained first anchor has no source contact index.
                if(history[j].count && history[j].id0==255)
                {
                    if(!iteration) return false;
                    ++reused;
                }
            }
            if(std::find(previous.begin(),previous.end(),PX_MAX_U32)!=previous.end()) return false;
            if(resting)
            {
                const auto& fixed=history[previous[locations[fixedPair].patch]];
                if(fixed.count!=1 || fixed.broken || fixed.id0!=(iteration ? 255u : 0u))
                {
                    std::fprintf(stderr,"SDF resting pair: step %u anchors %u broken %u source %u\n",
                                 iteration,fixed.count,fixed.broken,fixed.id0);
                    return false;
                }
            }
            for(unsigned j=0;j<points;++j)
            {
                if(!PxIsFinite(impulses[j]) || impulses[j]<0) return false;
                if(impulses[j]>0) ++loaded;
            }
            if(gather)
            {
                const auto* out=reinterpret_cast<const float*>(
                    static_cast<const PxU8*>(world.output.mapped)+world.pass.forceOffset());
                if(std::memcmp(impulses+protectedPoints,out+protectedPoints,(points-protectedPoints)*sizeof(float)) ||
                   !std::all_of(out,out+protectedPoints,[](float v) { return v==0.5f; })) return false;
            }
        }
        if(gather) std::printf("SDF %s %s%s: %u/%u patches, %u points, 2 frames, %u loaded, %u anchors, %u reused patches,"
                               " exact streams and forces\n",pgs ? "PGS" : "TGS",dynamic ? "dynamic" : "static",resting ? " resting" : "",
                               range.count,patches,points,loaded,anchors,reused);
        return loaded!=0 && anchors!=0 && (!resting || reused!=0);
    }
};
#include "LinkGatherRegression.h"
static bool checkSdfSolver(regression::sdf::ContactReplay& world)
{
    SdfSolve solver(world);
    if(!solver.pass.init() || !testLinkReports(solver,false,false) || !testLinkReports(solver,true,true)) return false;
    for(bool dynamic:{false,true})
    for(bool pgs:{false,true})
    {
        std::vector<char> control[2];
        const unsigned faults=solver.locations[solver.managers-1].patches==128 ? 4 : 3;
        if(!pgs && !dynamic) for(unsigned i=1;i<=faults;++i) if(!solver.run(dynamic,pgs,true,i,control))
        {
            std::fprintf(stderr,"SDF solver fault %u failed\n",i);
            return false;
        }
        if(!solver.run(dynamic,pgs,false,0,control) || !solver.run(dynamic,pgs,true,0,control)) return false;
        if(dynamic && !solver.run(dynamic,pgs,true,0,control,true)) return false;
        if(faults==4)
        {
            std::vector<char> rest[2];
            if(!solver.run(dynamic,pgs,false,0,rest,false,true) ||
               !solver.run(dynamic,pgs,true,0,rest,false,true)) return false;
        }
    }
    return true;
}
