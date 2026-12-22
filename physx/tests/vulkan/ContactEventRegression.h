// SPDX-License-Identifier: Apache-2.0
#pragma once

// A bucket index is not a scene manager index or an island edge. Keep an
// independent sparse table and run the actual low-level objects for four
// frames. Consume only changed entries to maintain the contact edge set.
struct SceneContacts
{
    vk::ContactEvents events;
    std::vector<PxsContactManager> managers;
    std::vector<PxsContactManager*> slots;
    std::unique_ptr<ContactIslands> graph;
    PxBitMap activeEdges;
    unsigned added=0,removed=0;
    bool init(const regression::primitive::Case& c)
    {
        graph.reset(new ContactIslands);
        managers.clear();
        activeEdges.release();
        const auto n=uint32_t(c.pairs.size());
        managers.reserve(n);
        slots.resize(n);
        for(uint32_t i=0;i<n;++i)
        {
            managers.emplace_back(3*(n-i)+7);
            slots[i]=&managers.back();
            auto& unit=slots[i]->getWorkUnit();
            unit.mStatusFlags=PxU8(c.results[i].state>>16);
            unit.mNpIndex=i<<7;
            unit.mTorsionalPatchRadius=unit.mMinTorsionalPatchRadius=0;
            if(i%7==5) unit.mFlags|=PxcNpWorkUnitFlag::eDISABLE_RESPONSE;
            graph->insert(*slots[i],i);
            if((c.results[i].state&0xff00u) && !(unit.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE))
                if(!activeEdges.growAndSet(unit.mEdgeIndex)) return false;
        }
        return true;
    }
    bool publish(const vk::ContactChangeHeader& h,const regression::primitive::Case& c,PxsContactManagerOutput* out,unsigned limit)
    {
        const auto n=uint32_t(c.pairs.size());
        const vk::ContactBucket bucket={&h,sizeof(h)+h.total*sizeof(vk::ContactChange),slots.data(),n,nullptr,limit};
        PxBitMap changed;
        if(!changed.growAndSet(1) || !events.publish(&bucket,1,changed) || !changed.boundedTest(1)) return false;
        if(events.getNbLostFoundPatchManagers()!=h.total-h.touches) return false;
        unsigned found=0,lost=0;
        for(unsigned j=0;j<events.getNbLostFoundPatchManagers();++j)
        {
            auto* manager=events.getLostFoundPatchManagers()[j];
            const auto& e=events.getLostFoundPatchOutputCounts()[j];
            const auto& u=manager->getWorkUnit();
            const auto& expected=c.results[u.mNpIndex>>7];
            if(!expected.patchChanged || e.nbPatches!=PxU8(expected.state>>8) ||
               e.prevPatches!=PxU8(expected.state>>24) || e.statusFlag!=PxU8(expected.state>>16)) return false;
            if(u.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE) continue;
            if(e.nbPatches)
            {
                if(activeEdges.boundedTest(u.mEdgeIndex) || !activeEdges.growAndSet(u.mEdgeIndex)) return false;
                ++added;
            }
            else
            {
                if(!activeEdges.boundedTest(u.mEdgeIndex)) return false;
                activeEdges.reset(u.mEdgeIndex);
                ++removed;
            }
        }
        for(uint32_t i=0;i<n;++i)
        {
            const auto& r=c.results[i];
            const auto& u=slots[i]->getWorkUnit();
            const bool response=r.count && !(u.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE);
            if(bool(activeEdges.boundedTest(u.mEdgeIndex))!=response ||
               bool(changed.boundedTest(slots[i]->getIndex()))!=bool(r.touchChanged) ||
               u.mStatusFlags!=PxU8(r.state>>16) || slots[i]->getTouchIdx()!=(r.count ? 1 : -1)) return false;
            if(r.touchChanged)
            {
                if(r.count) ++found;
                else ++lost;
            }
        }
        return found==events.newTouches() && lost==events.lostTouches() &&
               graph->step(events,slots,out,changed,activeEdges);
    }
};

bool testContactEvents()
{
    PxsContactManager a(75),b(9);
    PxsContactManager* slots[]={&a,&b};
    a.getWorkUnit().mFlags=PxcNpWorkUnitFlag::eDYNAMIC_BODY0|PxcNpWorkUnitFlag::eOUTPUT_CONSTRAINTS;
    b.getWorkUnit().mFlags=PxcNpWorkUnitFlag::eHAS_KINEMATIC_ACTOR;
    if(vk::ContactEvents::initialState(a,1,1)!=0x000a0100u ||
       vk::ContactEvents::initialState(b,-1,0)!=0x00410000u ||
       vk::ContactEvents::initialState(b,0,0)!=0x00400000u) return false;
    struct Packet { vk::ContactChangeHeader header; vk::ContactChange list[2]; };
    Packet old={{0,1,1,2,0,0,0,0},{{0,0,1,9,0},{0,0,1,9,0}}};
    Packet fresh={{0,1,1,2,1,2,0,0},{{0,1,0,66,0},{0,1,0,66,0}}};
    vk::ContactEvents events;
    for(unsigned fault=0;fault<7;++fault)
    {
        Packet copy=fresh;
        PxsContactManagerOutput shadow[2]={};
        shadow[0].nbPatches=1;
        vk::ContactBucket buckets[]={{&old.header,sizeof(old),slots,1,shadow},{&copy.header,sizeof(copy),slots+1,1,shadow+1}};
        if(fault==0) copy.header.total=3;
        if(fault==1) copy.list[1].slot=1;
        if(fault==2) copy.header.status=1;
        if(fault==3) buckets[1].bytes--;
        if(fault==4) copy.list[1].previous=1;
        if(fault==5) buckets[1].managers=nullptr;
        a.getWorkUnit().mStatusFlags=10;
        b.getWorkUnit().mStatusFlags=65;
        PxBitMap changed;
        bool ok=events.publish(buckets,2,changed);
        if(fault<6)
        {
            if(ok || events.getNbLostFoundPatchManagers() || changed.size() || shadow[0].nbPatches!=1 || shadow[1].nbPatches ||
               a.getWorkUnit().mStatusFlags!=10 || b.getWorkUnit().mStatusFlags!=65) return false;
        }
        else if(!ok || shadow[0].nbPatches || shadow[1].nbPatches!=1 ||
                events.newTouches()!=1 || events.lostTouches()!=1 || !changed.boundedTest(75) ||
                !changed.boundedTest(9) || a.getTouchIdx()!=-1 || b.getTouchIdx()!=1 ||
                events.getNbLostFoundPatchManagers()!=2 || events.getLostFoundPatchManagers()[0]!=&a ||
                events.getLostFoundPatchManagers()[1]!=&b) return false;
    }
    return true;
}
