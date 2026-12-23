// SPDX-License-Identifier: Apache-2.0
#pragma once

// Interleave keys across nine workgroups. One body appears on both sides,
// and several different pairs share the same leading node.
static bool testThresholdKernel(vk::Context& ctx)
{
    constexpr unsigned count=1025, groups=17, bodies=groups+2, patches=4, points=6;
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
        vk::TgsManifold data[count*patches];
    };
    auto source=std::make_unique<Source>();
    std::vector<float> forces(1+count*patches*points);
    std::vector<vk::ThresholdJob> jobs(count);
    float sums[groups]={},own[count]={};
    scene.slots[0].node=UINT32_MAX;
    scene.slots[1].node=0;
    scene.slots[0].reportThreshold=scene.slots[1].reportThreshold=PX_MAX_F32;
    for(unsigned i=0;i<count;i++)
    {
        unsigned g=i%groups;
        jobs[i]={i*patches,patches,count-i-1,i%2};
        for(unsigned j=0;j<patches;j++)
        {
            auto& m=source->data[i*patches+j];
            m.bodyA=g+2;
            m.bodyB=g%2;
            if(i%2) std::swap(m.bodyA,m.bodyB);
            m.flags=1;
            m.count=points;
            m.writeback=(i*patches+j)*points;
            for(unsigned k=0;k<points;k++)
            {
                float value=i%13 ? float(1+(i+j+k)%3)/1024.f : 0.f;
                forces[1+m.writeback+k]=value;
                own[i]+=value;
            }
        }
        sums[g]+=own[i];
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
        bodies-1,bodies,count*patches,count,count,count*patches*points,sizeof(float),dt};
    for(unsigned error : {0u,1u,2u,4u,8u,0u})
    {
        auto& last=source->data[count*patches-1];
        const auto saved=last;
        if(error==1) jobs.back().patches=5;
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
    std::puts("Force thresholds: 1025 interleaved jobs, 17 keys, 24600 impulses and error recovery: PASS");
    return true;
}
