// SPDX-License-Identifier: Apache-2.0
#pragma once

// Interleave keys across nine workgroups. One body appears on both sides,
// and several different pairs share the same leading node.
static bool testThresholdKernel(vk::Context& ctx)
{
    constexpr unsigned count=1027, groups=17, bodies=groups+2, patches=4, points=6;
    constexpr unsigned entries=(count-4)*patches+128+255+256+896;
    constexpr float dt=1.f/64;
    struct Scene
    {
        vk::TgsBodySim sim[bodies-1];
        vk::TgsNode nodes[bodies-1];
        vk::TgsBodySlot slots[bodies];
    } scene={};
    struct Source
    {
        vk::TgsPrepBody frames[bodies];
        vk::TgsManifold data[entries];
    };
    auto source=std::make_unique<Source>();
    std::vector<float> forces(1+entries*points);
    std::vector<vk::ThresholdJob> jobs(count);
    float sums[groups]={},own[count]={};
    scene.slots[0].node=UINT32_MAX;
    scene.slots[1].node=0;
    scene.slots[0].reportThreshold=scene.slots[1].reportThreshold=PX_MAX_F32;
    unsigned first=0;
    for(unsigned i=0;i<count;i++)
    {
        unsigned g=i%groups;
        const unsigned span=i==1 ? 128 : i==3 ? 255 : i==5 ? 256 : i==7 ? 896 : patches;
        jobs[i]={first,span,count-i-1,i%2};
        for(unsigned j=0;j<span;j++)
        {
            auto& m=source->data[first+j];
            m.bodyA=g+2;
            m.bodyB=g%2;
            if(i%2) std::swap(m.bodyA,m.bodyB);
            m.flags=1;
            m.count=points;
            m.writeback=(first+j)*points;
            for(unsigned k=0;k<points;k++)
            {
                float value=i%13 ? float(1+(i+j+k)%3)/1024.f : 0.f;
                forces[1+m.writeback+k]=value;
                own[i]+=value;
            }
        }
        sums[g]+=own[i];
        first+=span;
    }
    for(unsigned g=0;g<groups;g++)
    {
        auto& slot=scene.slots[g+2];
        slot.node=groups-g;
        slot.reportThreshold=g==0 ? PX_MAX_F32 : g==1 ? 0.f : sums[g]/dt+float(int(g%3)-1);
    }

    vk::ForceThreshold pass(ctx);
    DeviceBuffers buf(ctx);
    auto& packet=buf.host[4];
    if(!pass.init() || !packet.create(ctx,vk::ThresholdStream::packetBytes(count),true)) return false;
    vk::ThresholdStream stream={buf.device[0],buf.device[1],buf.device[2],buf.device[3],packet,
        bodies-1,bodies,entries,count,count,entries*points,sizeof(float),dt};
    for(unsigned fault : {0u,1u,2u,4u,8u,16u,0u})
    {
        const unsigned error=fault==16 ? 1 : fault;
        auto& last=source->data[entries-1];
        const auto saved=last;
        if(fault==1) jobs.back().patches=5;
        if(fault==16) jobs[7].patches=897;
        if(error==2) source->data[0].bodyA=bodies;
        if(error==4) last.writeback=stream.forceCount;
        const float end=forces.back();
        if(error==8) forces.back()=std::numeric_limits<float>::quiet_NaN();
        if(!pass.begin() || !buf.upload(pass.cmd,0,&scene,sizeof(scene)) ||
           !buf.upload(pass.cmd,1,source.get(),sizeof(Source)) ||
           !buf.upload(pass.cmd,2,forces.data(),forces.size()*sizeof(float)) ||
           !buf.upload(pass.cmd,3,nullptr,stream.scratchBytes(count))) return false;
        std::memcpy(packet.mapped,jobs.data(),jobs.size()*sizeof(jobs[0]));
        auto bad=stream;
        bad.forceCount++;
        if(pass.record(pass.cmd,bad) || !pass.record(pass.cmd,stream) || !pass.finish()) return false;
        last=saved;
        source->data[0].bodyA=2;
        jobs.back().patches=patches;
        jobs[7].patches=896;
        forces.back()=end;
        const auto* header=static_cast<const vk::ThresholdHeader*>(packet.mapped);
        if(header->error!=error || header->count>count) return false;
        if(error) continue;
        const auto* records=reinterpret_cast<const vk::ThresholdEvent*>(header+1);
        bool seen[count]={};
        for(unsigned j=0;j<header->count;j++)
        {
            const auto& r=records[j];
            if(r.manager>=count) return false;
            const unsigned i=count-r.manager-1,g=i%groups;
            const auto& slot=scene.slots[g+2];
            const bool above=own[i]>0 && sums[g]>slot.reportThreshold*dt;
            const unsigned peer=scene.slots[g%2].node;
            if(seen[i] || r.node0!=PxMin(peer,slot.node) || r.node1!=PxMax(peer,slot.node) ||
               r.impulse!=own[i] || r.limit!=slot.reportThreshold || r.exceeded!=unsigned(above) ||
               r.total!=(above ? sums[g] : 0.f)) return false;
            seen[i]=true;
        }
        for(unsigned i=0;i<count;i++)
        {
            unsigned g=i%groups;
            bool above=own[i]>0 && sums[g]>scene.slots[g+2].reportThreshold*dt;
            if(seen[i]!=(above || jobs[i].previous)) return false;
        }
    }
    std::printf("Force thresholds: %u interleaved jobs, %u keys, %u impulses, 128/255/256/896 patches and error recovery: PASS\n",
                count,groups,entries*points);
    return true;
}
