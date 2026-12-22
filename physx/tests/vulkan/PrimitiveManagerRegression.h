// SPDX-License-Identifier: Apache-2.0
#pragma once

bool testManagers(vk::PrimitiveNphase& pass,std::istream& ref)
{
    using namespace regression::primitive;
    constexpr unsigned bucket=7;
    std::vector<PxsContactManager> managers;
    managers.reserve(capacity);
    for(unsigned i=0;i<capacity;++i)
    {
        managers.emplace_back(5*i+19);
        auto& unit=managers.back().getWorkUnit();
        unit.mFlags=PxcNpWorkUnitFlag::eDYNAMIC_BODY0|PxcNpWorkUnitFlag::eOUTPUT_CONSTRAINTS;
        unit.mNpIndex=PX_MAX_U32;
        unit.mStatusFlags=0;
        unit.mEdgeIndex=2*i+1;
    }
    IG::GPUExternalData graph;
    if(!graph.mFirstPartitionEdges.resize(2*capacity,nullptr)) return false;
    unsigned indices[4]={PX_MAX_U32,PX_MAX_U32,PX_MAX_U32,PX_MAX_U32};
    graph.setEdgeNodeIndexPtr(indices);
    PartitionEdge first(255),second(255),disabled(257),refreshed(9);
    first.mNextPatch=&second;
    first.mUniqueIndex=0;
    second.mUniqueIndex=3;
    disabled.mUniqueIndex=1;
    refreshed.mUniqueIndex=2;
    graph.setFirstPartitionEdge(255,&first);
    graph.setFirstPartitionEdge(257,&disabled);
    graph.setFirstPartitionEdge(9,&refreshed);
    managers[128].getWorkUnit().mFlags|=PxcNpWorkUnitFlag::eDISABLE_RESPONSE;
    vk::PrimitiveManagers table(bucket);
    DeviceBuffers persistent(pass.ctx);
    vk::ContactEvents events;
    ContactStats stats;
    const auto cmd=pass.cmd;
    constexpr auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,copy=VK_PIPELINE_STAGE_TRANSFER_BIT;
    unsigned processed=0,errors=0;
    std::vector<char> before(capacity*sizeof(vk::PrimitiveContact),char(0x7d));
    auto add=[&](unsigned id) {
        auto& manager=managers[id];
        manager.getWorkUnit().mStatusFlags=0;
        return table.add(manager,0,0) && !table.add(manager,0,0);
    };
    for(unsigned step=0;step<5;++step)
    {
        const auto ids=managerOrder(step);
        auto c=managerCase(step,ids);
        const auto n=unsigned(ids.size());
        if(step==0 || step==4)
        {
            for(auto id:ids) if(!add(id)) return false;
        }
        if(step==1)
        {
            for(unsigned i:{131u,1u,130u,126u})
                if(!table.remove(managers[i]) || table.remove(managers[i])) return false;
            if(!table.refresh(managers[4]) || !table.refresh(managers[129]) ||
               !add(130) || !add(132) || !add(1) || !table.remove(managers[132]) ||
               !table.refresh(managers[129])) return false;
            if(table.prepare(&graph,3)) return false;
            second.mNextPatch=&first;
            if(table.prepare(&graph,4)) return false;
            second.mNextPatch=nullptr;
        }
        if(step==2)
        {
            for(unsigned i:{129u,1u,130u}) if(!table.remove(managers[i])) return false;
            if(!table.refresh(managers[4])) return false;
        }
        if(step==3) for(auto id:managerOrder(2)) if(!table.remove(managers[id])) return false;
        if(table.count()!=n || table.slots()) return false;
        for(unsigned fault=step==1 ? 3 : 0;;--fault)
        {
            if(!table.prepare(&graph,4) || table.prepare() || table.remove(managers[0]) || table.refresh(managers[0]))
                return false;
            for(unsigned i=0;i<n;++i)
                if(table.slots()[i]!=&managers[ids[i]]) return false;
            auto bytes=c.pack();
            if(n)
            {
                std::vector<vk::PrimitiveRemap> entries(table.remap(),table.remap()+n);
                if(fault==1) entries.back().previous=table.residentCount();
                if(fault==2) entries.back()=entries[0];
                if(fault==3) entries[n-2]={PX_MAX_U32,3u<<16};
                const auto at=bytes.size();
                bytes.resize(at+((n*sizeof(entries[0])+15)&~size_t(15)));
                std::memcpy(bytes.data()+at,entries.data(),n*sizeof(entries[0]));
            }
            DeviceBuffers io(pass.ctx);
            auto* d=io.device;
            auto* h=io.host;
            auto& contacts=persistent.device[2];
            vk::PrimitiveStream s={d[0],d[1],contacts,d[3],n,uint32_t(c.shapes.size()),uint32_t(c.materials.size()),
                                    uint32_t(c.poses.size()),0,&d[4],nullptr,true,table.residentCount()};
            if(!pass.begin() || !io.upload(cmd,0,bytes.data(),bytes.size()) ||
               !io.upload(cmd,1,c.poses.data(),c.poses.size()*sizeof(c.poses[0])) ||
               !persistent.upload(cmd,2,step==0 ? before.data() : nullptr,before.size()) ||
               !io.upload(cmd,3,nullptr,s.statusBytes()) || !io.upload(cmd,4,nullptr,vk::ContactChanges::bytes(n)))
                return false;
            if(n)
            {
                for(unsigned index:{0u,3u})
                {
                    d[index].size-=4;
                    if(pass.record(cmd,s)) return false;
                    d[index].size+=4;
                }
            }
            if(!pass.record(cmd,s)) return false;
            barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,copy,VK_ACCESS_TRANSFER_READ_BIT);
            persistent.download(cmd,2,2);
            io.download(cmd,3,3);
            io.download(cmd,4,4);
            barrier(cmd,copy,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
            if(!pass.finish()) return false;
            const auto& header=*static_cast<const vk::ContactChangeHeader*>(h[4].mapped);
            const auto code=*static_cast<const uint32_t*>(h[3].mapped);
            const auto* actual=static_cast<const vk::PrimitiveContact*>(persistent.host[2].mapped);
            if(code!=(fault ? 16u : 0u) || code!=header.status || header.pairs!=n ||
               table.finish(code)!=!fault || table.finish(0)) return false;
            if(fault)
            {
                for(unsigned id:indices) if(id!=PX_MAX_U32) return false;
                if(header.total || table.slots() || !checkBytes(actual,before.data(),before.size(),"preserved slots"))
                    return false;
                ++errors;
                continue;
            }
            if(step==1 && (indices[0]!=((1u<<7)|bucket) || indices[3]!=indices[0] ||
                          indices[1]!=PX_MAX_U32 || indices[2]!=((126u<<7)|bucket) ||
                          (managers[4].getWorkUnit().mStatusFlags&PxcNpWorkUnitStatusFlag::eREFRESHED_WITH_TOUCH)))
                return false;
            vk::ContactChangeHeader expected={};
            if(n && !ref.read(reinterpret_cast<char*>(&expected),sizeof(expected))) return false;
            if(!checkBytes(&header,&expected,sizeof(header),"manager totals") || header.total>2*n) return false;
            if(n)
            {
                std::vector<vk::ContactChange> changes(header.total);
                size_t size=changes.size()*sizeof(changes[0]);
                if(size && (!ref.read(reinterpret_cast<char*>(changes.data()),size) ||
                   !checkBytes(&header+1,changes.data(),size,"manager events"))) return false;
                if(!ref.read(reinterpret_cast<char*>(c.results.data()),n*sizeof(c.results[0]))) return false;
            }
            const vk::ContactBucket b={&header,h[4].size,table.slots(),n};
            PxBitMap changed;
            if(!events.publish(&b,1,changed)) return false;
            for(unsigned i=0;i<n;++i)
            {
                auto& manager=managers[ids[i]];
                auto& r=c.results[i];
                const auto& a=actual[i];
                if(table.slots()[i]!=&manager || manager.getWorkUnit().mNpIndex!=((i<<7)|bucket) ||
                   bool(changed.boundedTest(manager.getIndex()))!=bool(r.touchChanged) ||
                   manager.getTouchIdx()!=(r.count ? 1 : -1) || a.count!=r.count) return false;
                stats.vector(a.normalRestitution,r.normalRestitution,"manager normal",i);
                for(unsigned j=0;j<a.count;++j)
                {
                    stats.vector(a.points[j],r.points[j],"manager point",i);
                    stats.sample(a.points[j].w,r.points[j].w,"manager depth",i);
                    r.points[j].w=a.points[j].w;
                }
                if(!stats.valid || !checkBytes(&a,&r,sizeof(a),"manager history")) return false;
            }
            processed+=n;
            std::memcpy(before.data(),actual,before.size());
            break;
        }
    }
    std::printf("Manager migration: %u pairs, %u faults retried, removal, refresh, reuse, partition edges and empty bucket checked\n",
                processed,errors);
    return processed==518 && errors==3;
}
