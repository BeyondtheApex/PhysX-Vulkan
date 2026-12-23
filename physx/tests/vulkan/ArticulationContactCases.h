// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ArticulationCases.h"

namespace regression { namespace articulation {
struct ContactCases
{
    static constexpr uint32_t maximum=7;
    static constexpr float bounce=-.5f,bias=.75f;
    std::vector<physx::vk::TgsPrepBody> bodies;
    std::vector<ContactRigid> rigid;
    std::vector<ImpulseRange> ranges;
    std::vector<ContactTask> tasks;
    uint32_t slabs=0;
    uint32_t groups=0;
    static constexpr unsigned iterations=8;
    static constexpr uint32_t dynamicId=2;
    std::vector<uint32_t> ends,firstLane,successor;
    std::vector<uint32_t> ordinary;
    static constexpr float target=2.5f,cap=.625f;
    uint32_t ring=1;
    // Simulate rigid constraints already marked in a shared mask.
    void seed(uint32_t* mask,uint32_t stride) const
    {
        mask[dynamicId]=1;
        if(groups>=32) mask[dynamicId]|=1u<<31;
        if(groups>=64) mask[dynamicId+stride]=1u<<31;
        if(groups>=65) mask[dynamicId+2*stride]=1;
    }
    std::vector<LinkContact> properties;
    std::vector<physx::vk::TgsManifold> patches;
    std::vector<physx::vk::TgsFrictionCache> anchors;
    std::vector<physx::vk::TgsPoint> points;
    // Generate link-static or same-tree contacts in traversal order.
    // Include roots, repeated links and sparse children.
    void makeInternal(const Batch& b,bool self=false)
    {
        const auto oldPatches=patches;
        const auto oldAnchors=anchors;
        const auto oldPoints=points;
        patches.clear(); anchors.clear(); points.clear();
        for(uint32_t a=0;a<b.trees.size();++a)
        {
            const auto& t=b.trees[a];
            const uint32_t count=a==0?(self?32u:16u):3u+a%7;
            for(uint32_t j=0;j<count;++j)
            {
                const uint32_t link=t.first+(j<2?0:1+(j-2)*(t.count-1)/(count-2));
                uint32_t index=(13*a+7*j+1)%uint32_t(oldPatches.size());
                if(!oldPatches[index].count) ++index;
                auto m=oldPatches[index];
                const uint32_t id=uint32_t(bodies.size())+link;
                uint32_t other=(a+j/2)%2;
                if(self)
                {
                    // Both orientations, repeated pairs, common ancestors
                    // other than the root, and paths spanning multiple words.
                    uint32_t local=j%3==0?t.count-1:j%3==1?0:t.count/2;
                    if(link==t.first+local) local=(local+1)%t.count;
                    other=uint32_t(bodies.size())+t.first+local;
                }
                m.bodyA=j%2?other:id;
                m.bodyB=j%2?id:other;
                m.slab=UINT32_MAX;
                m.firstPoint=uint32_t(points.size());
                m.firstRow=m.firstPoint+4*uint32_t(patches.size());
                for(uint32_t k=0;k<m.count;++k)
                {
                    auto pt=oldPoints[oldPatches[index].firstPoint+k];
                    const auto pos=b.links[link].position;
                    pt.positionSeparation={pos.x+.0625f*k,pos.y-.125f,pos.z+.0001f,pt.positionSeparation.w};
                    points.push_back(pt);
                }
                patches.push_back(m);
                anchors.push_back(oldAnchors[index]);
            }
        }
    }
    ContactCases(const Batch& b,bool oblique,bool coupled=false,bool mixed=false)
    {
        bodies.resize(3);
        rigid.resize(3);
        // Solver-space test inputs. Static and kinematic velocities
        // have already been included in the prepared target.
        rigid[1].velocity={{.25f,.375f,-.0625f,0},{-.5f,.125f,.875f,0}};
        rigid[1].displacement={{-.001f,.025f,.003f,0},{.005f,-.006f,.002f,0}};
        for(unsigned i=0;i<3;++i)
        {
            auto& body=bodies[i];
            body.rotation={0,0,.6f,.8f};
            body.position={.5f,-.0625f,.25f,0};
            body.maxImpulse=i?5.f:3.402823466e38f;
            if(!i) continue;
            body.linearMass={.375f,-.25f,1.625f,.5f};
            body.angularClamp={.5f,.0625f,-.125f,-10.f};
            body.inertia0={.875f,.0625f,-.125f,0};
            body.inertia1={.0625f,1.f,.03125f,0};
            body.inertia2={-.125f,.03125f,.75f,0};
            body.kinematic=i==2;
            body.slop=.0005f;
        }
        const uint32_t links=uint32_t(b.links.size());
        groups=oblique?65u:links<10?1u:links==778?32u:37u;
        properties.resize(links);
        patches.resize(links);
        anchors.resize(links);
        for(uint32_t i=0;i<links;++i)
        {
            properties[i]={-float(1+i%8),i%4==1?.005f:0.f,{}};
            const auto& l=b.links[i];
            auto& m=patches[i];
            auto& f=anchors[i];
            const uint32_t a=3+i,partner=i%5;
            const uint32_t other=partner<3?partner:3+(i+(partner==3?1:links/2))%links;
            m.bodyA=i%2?other:a;
            m.bodyB=i%2?a:other;
            m.slab=i%groups;
            m.outA=3*i;
            m.outB=3*i+1;
            m.firstPoint=uint32_t(points.size());
            m.count=i%41==0?0u:1+i%maximum;
            m.firstRow=m.firstPoint+4*i;
            m.flags=(i%3?2u:0)|(i%4?4u:0)|(i%7>=3?16u:0);
            m.normalRestitution=i%3==0?physx::vk::TgsVector{0,1,0,0}:i%3==1?
                physx::vk::TgsVector{1,0,0,0}:physx::vk::TgsVector{0,.6f,.8f,0};
            // Nonzero xyz distinguishes dot-product rounding orders on both endpoints.
            if(oblique) m.normalRestitution={2.f/7.f,-3.f/7.f,6.f/7.f,0};
            m.normalRestitution.w=i%4<2?.625f:i%4==2?-27.f:0.f;
            m.material={.002f,.675f,.5f,1.25f};
            m.scales={i%13?.75f:0.f,i%17?1.25f:0.f,i%11?1.f:0.f,i%19?.875f:0.f};
            m.torsionRadius=i%2?.75f:0.f;
            m.minRadius=i%2?.02f:0.f;
            for(uint32_t j=0;j<m.count;++j)
            {
                const float d=.003f*float(int((i+j)%11)-6);
                points.push_back({{l.position.x+.0625f*j,l.position.y-.125f,l.position.z+.0001f,d},
                                  {.125f,-.25f*float(j),.375f,j%2?.125f:12.f}});
            }
            f.count=m.count?i%3:0;
            if(!f.count) m.flags|=8;
            f.id0=m.count?m.count-1:0;
            f.id1=m.count/2;
            for(uint32_t k=0;k<f.count;++k)
            {
                const float arm=k?.001f:.25f;
                f.localA[k]={arm,-.5f,-.125f,0};
                f.localB[k]={-arm,.25f,.5f,0};
            }
        }
        ranges.resize(b.trees.size());
        tasks.resize(links);
        auto tree=[&](uint32_t id){return id<rigid.size()?UINT32_MAX:b.links[id-rigid.size()].tree;};
        uint32_t dynamicCount=0;
        for(const auto& m:patches)
        {
            if(!m.count) continue;
            const uint32_t x=tree(m.bodyA),y=tree(m.bodyB);
            if(x!=UINT32_MAX) ++ranges[x].count;
            if(y!=UINT32_MAX && x!=y) ++ranges[y].count;
            if(m.bodyA==1 || m.bodyB==1) ++dynamicCount;
        }
        for(auto& span:ranges)
        {
            span.first=slabs;
            slabs+=span.count;
        }
        std::vector<uint32_t> used(ranges.size());
        for(uint32_t i=0;i<links;++i)
        {
            const auto& m=patches[i];
            if(!m.count) continue;
            const uint32_t x=tree(m.bodyA),y=tree(m.bodyB);
            auto refs=[&](uint32_t id,uint32_t t){return t!=UINT32_MAX?ranges[t].count:id==1?dynamicCount:1u;};
            auto next=[&](uint32_t t){return t==UINT32_MAX?UINT32_MAX:ranges[t].first+used[t]++;};
            const uint32_t slot=next(x);
            tasks[i]={refs(m.bodyA,x),refs(m.bodyB,y),slot,x==y?slot:next(y)};
        }
        // Match the scene layout: world, prescribed bodies, dynamic bodies.
        std::swap(rigid[1],rigid[2]);
        std::swap(bodies[1],bodies[2]);
        ring=oblique?8u:1u;
        firstLane.assign(groups,UINT32_MAX);
        std::vector<uint32_t> seen(groups,UINT32_MAX);
        for(uint32_t i=0;i<links;++i)
        {
            auto& m=patches[i];
            if(m.bodyA==1 || m.bodyA==2) m.bodyA=3-m.bodyA;
            if(m.bodyB==1 || m.bodyB==2) m.bodyB=3-m.bodyB;
            if(!m.count || (m.bodyA!=dynamicId && m.bodyB!=dynamicId)) continue;
            if(seen[m.slab]==ends.size()) ends.push_back(i);
            seen[m.slab]=uint32_t(ends.size());
            if(firstLane[m.slab]==UINT32_MAX)
                firstLane[m.slab]=192*(i/32)+i%32+(m.bodyA==dynamicId?0:96);
        }
        ends.push_back(links);
        if(coupled)
        {
            // One physical slot per tree and slab, reused on the next
            // partition. Keep a true matching even across self pairs.
            ends.clear();
            for(uint32_t end=groups;end<links;end+=groups) ends.push_back(end);
            ends.push_back(links);
            slabs=groups*uint32_t(ranges.size());
            for(uint32_t a=0;a<ranges.size();++a) ranges[a]={a*groups,groups,0,0};
            for(uint32_t i=0;i<links;++i)
            {
                const auto& m=patches[i];
                if(!m.count) continue;
                auto slot=[&](uint32_t id){return id<rigid.size()?UINT32_MAX:tree(id)*groups+m.slab;};
                tasks[i]={1,1,slot(m.bodyA),slot(m.bodyB)};
            }
        }
        if(mixed)
        {
            // Insert a second rigid body before the links. It only has
            // ordinary contacts, while body 2 belongs to both streams.
            bodies.push_back(bodies[dynamicId]);
            rigid.push_back({{{.125f,-.375f,.875f,0},{-.625f,.0625f,.25f,0}},{}});
            for(auto& m:patches)
            {
                if(m.bodyA>=3) ++m.bodyA;
                if(m.bodyB>=3) ++m.bodyB;
            }
            firstLane.resize(2*groups,UINT32_MAX);
            for(uint32_t r=0;r<ends.size();++r)
            {
                const uint32_t preferred[]={1,6,groups-1,2,0};
                uint32_t s=preferred[r%5];
                while(r*groups+s<ends[r])
                {
                    const auto& m=patches[r*groups+s];
                    if(!m.count || (m.bodyA!=dynamicId && m.bodyB!=dynamicId)) break;
                    s=(s+1)%groups;
                }
                ordinary.push_back(s);
                firstLane[s]=firstLane[s+groups]=0;
            }
        }
        successor.resize(firstLane.size());
        for(uint32_t i=0;i<firstLane.size();++i)
        {
            const uint32_t origin=i-i%groups,limit=origin+groups;
            uint32_t begin=origin+i%groups/ring*ring,end=begin+ring<limit?begin+ring:limit,next=i;
            do {next=next+1==end?begin:next+1;} while(next!=i && firstLane[next]==UINT32_MAX);
            successor[i]=next;
        }
    }
};
struct ContactSample
{
    ContactResult result;
    float forces[ContactCases::maximum+4];
    uint32_t broken;
    uint32_t active,ref0,ref1,pad;
};
static_assert(sizeof(ContactSample)==192,"Contact solve trace ABI");
} }
