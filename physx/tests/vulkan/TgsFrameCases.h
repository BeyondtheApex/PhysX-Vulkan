// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsStaticCases.h"
#include "DirectRigidCases.h"
#include "../../source/vulkan/TgsFrameData.h"

namespace regression {
struct FrameCase : StaticCase
{
    using Sim=physx::vk::TgsBodySim;
    std::vector<Sim> sims;
    std::vector<physx::vk::TgsNode> nodes;
    std::vector<physx::vk::TgsBodySlot> slots;
    bool stabilize;
    bool direct=false;
    unsigned mode,step=0;
    FrameCase(uint32_t pairs,unsigned contactMode,bool forces,bool stabilization,bool realtime)
        : StaticCase(pairs,contactMode==2,3,contactMode>=3 ? 1 : 5,true),sims(2*bodies.size()+7),nodes(sims.size()),
          slots(bodies.size()),stabilize(stabilization),mode(contactMode)
    {
        substepForces=forces;
        if(!realtime)
        {
            accelerationStep={0.125f,-9.8125f,0.5f,1.0f/64};
            invDt=16;
        }
        if(!mode)
        {
            patches.clear(); manifolds.clear(); points.clear(); rows.clear();
            cache.clear(); report.clear(); staticCounts.clear(); staticWidth=0;
        }
        slots[0].node=0xffffffffu;
        for(auto& node:nodes) node.solverIndex=0xffffffffu;
        for(uint32_t i=1;i<bodies.size();++i)
        {
            const uint32_t idx=uint32_t(sims.size())-2*i;
            slots[i].node=idx;
            auto& s=sims[idx];
            auto& f=frames[i];
            auto& node=nodes[idx];
            const auto& b=bodies[i];
            node.interactions=i%17;
            node.staticTouches=i%4;
            if(i<p.start) continue;
            s.position=f.position;
            s.rotation=f.rotation;
            s.linearMass=f.linearMass;
            s.angularClamp=f.angularClamp;
            s.inverseInertiaThreshold={0.25f,1.f,4.f,float(i)+1};
            s.actorRotation={0,0,0,1};
            s.actorPositionImpulse={0,0,0,f.maxImpulse};
            s.slop=f.slop;
            s.limitsDamping={256,256,0,0};
            s.sleepAngularScale.w=b.deltaScale.w;
            s.thresholds={0.01f,0.25f,0.005f,float(idx)};
            if(!mode)
            {
                const unsigned kind=i%13;
                s.flags=0xa000u|((i%2) ? 64u : 0u)|((i%3) ? 128u : 0u)|((i%4) ? 256u : 0u)|30u;
                s.position={float(i)/64,0.5f,-1.5f,0};
                s.rotation=kind==2 ? Vec{0.5f,0.5f,0.5f,0.5f} :
                           kind==7 ? Vec{0.0f,0.6f,0.0f,0.8f} : Vec{0,0,0,1};
                s.linearMass={0.5f,-0.25f,0.125f,i%5 ? 0.5f : 0.f};
                s.angularClamp={-0.125f,0.5f,0.25f,-10};
                s.limitsDamping={kind==3 ? 0.0625f : 100.f,kind==4 ? 0.125f : 100.f,
                                 kind==5 ? 128.f : 0.25f,0.125f};
                s.locks=uint16_t((i*19)%64);
                s.disableGravity=uint16_t(i%3==0);
                s.externalLinear={-0.25f,0,0.125f,0};
                s.externalAngular={0.125f,0,-0.25f,0};
                s.sleepLinearFreeze={0.125f,0,0,0.25f};
                s.sleepAngularScale={0,-0.0625f,0,i%3 ? 0.5f : 0.f};
                s.thresholds.y=i%4 ? 0.125f : 0.f;
                if(kind==6) s.inverseInertiaThreshold.z=0;
                if(kind==8) s.inverseInertiaThreshold={2,3,0.5f,16};
                if(kind==9) s.flags|=1;
                if(kind==10 || kind==11 || kind==12)
                {
                    s.disableGravity=1;
                    s.locks=0;
                    s.linearMass={0.001f,0,0,1};
                    s.angularClamp={0,0,0,-2};
                    s.externalLinear=s.externalAngular={};
                    s.sleepLinearFreeze={};
                    s.sleepAngularScale={0,0,0,0.5f};
                    s.thresholds.y=kind==10 ? 0.001f : 0.1f;
                    node.staticTouches=1;
                    node.interactions=3;
                    if(kind==12) s.flags|=1;
                }
            }
            // Dynamic prep frames are outputs of the device kernels.
            f={};
        }
    }
    std::vector<char> scene() const
    {
        std::vector<char> data;
        auto append=[&](const auto& a) {
            const char* src=reinterpret_cast<const char*>(a.data());
            data.insert(data.end(),src,src+a.size()*sizeof(a[0]));
        };
        append(sims); append(nodes); append(slots);
        return data;
    }
};

template<typename Visitor> bool visitFrames(Visitor&& visit,bool reference)
{
    for(unsigned mode:{0u,1u,2u})
        for(bool forces:{false,true})
            for(bool stabilize:{false,true})
                for(bool realtime:{false,true})
                    for(uint32_t pairs:{1u,17u,65u})
                    {
                        FrameCase c(pairs,mode,forces,stabilize,realtime);
                        if(!visit(c)) return false;
                    }
    // Replay GPU setters, integration and acceleration reporting together.
    for(bool forces:{false,true})
        for(bool stabilize:{false,true})
        {
            FrameCase c(65,0,forces,stabilize,false);
            c.direct=true;
            if(c.p.bodies>DirectCase::count || !visit(c)) return false;
        }
    // Consecutive steps on the same GPU state, including transitions to sleep.
    std::vector<FrameCase::Sim> previous;
    for(unsigned i=1;i<=12;++i)
    {
        FrameCase c(17,0,false,true,false);
        c.step=i;
        if(reference && i>1) c.sims=previous;
        if(!visit(c)) return false;
        if(reference) previous=c.sims;
    }
    // A moving kinematic platform carries 32 bodies. An additional 32
    // bodies fall freely. Both the scene and anchor cache persist on Vulkan.
    std::vector<physx::vk::TgsFrictionCache> anchors;
    // Also run a fixed floor, so the SDK's island-wide static touches and
    // per-body interaction counts can drive stabilization on the device.
    for(unsigned mode:{4u,3u,5u})
    for(unsigned i=1;i<=(mode==4 ? 1u : 120u);++i)
    {
        FrameCase c(32,mode,true,true,false);
        c.step=c.historyStep=i;
        c.previousCount=uint32_t(c.patches.size());
        if(c.previousCount!=32) return false;
        c.cache.resize(2*c.previousCount);
        c.points.assign(2*c.previousCount,{});
        c.report.resize(c.points.size()+(c.patches.size()+3)*13);
        c.accelerationStep.x=c.accelerationStep.z=0;
        c.frames[1].linearMass={0.25f,0,0,0};
        c.frames[1].position.x=float(i-1)/64;
        if(mode==4)
        {
            // Capsule/plane supplies two normal rows and two friction anchors.
            c.frames[1].position.y=0;
            c.frames[1].rotation={0.5f,0.5f,0.5f,0.5f};
            c.rows.resize(6*c.previousCount);
        }
        for(uint32_t id=c.p.start;id<c.slots.size();++id)
        {
            auto& s=c.sims[c.slots[id].node];
            s.position={0,0.5f,float(id)*2,0};
            s.rotation={0,0,0,1};
            s.linearMass={0,0,0,1};
            s.angularClamp={0,0,0,-4};
            s.sleepAngularScale.w=1;
            c.nodes[c.slots[id].node].staticTouches=0;
            if(mode==5) c.nodes[c.slots[id].node].interactions=0;
        }
        for(uint32_t j=0;j<c.previousCount;++j)
        {
            auto& m=c.manifolds[j];
            m.bodyB=c.patches[j].bodyB=mode==5 ? 0 : 1;
            m.firstPrevious=j;
            m.previousCount=i>1 ? 1 : 0;
            c.indices.push_back(j);
            const auto node=c.slots[m.bodyA].node;
            c.sims[node].linearMass.x=mode==5 ? 0.f : 0.25f;
            c.nodes[node].staticTouches=1;
            c.nodes[node].interactions=1;
            if(mode==5) c.slots[m.bodyA].interactions=c.slots[m.bodyA].staticTouches=1;
            // The only contact inputs are routing, history and work-unit
            // metadata. Both backends must generate the points and patch.
            m.manager=j;
            m.count=0;
            m.firstPoint=2*j;
            m.writeback=0xffffffffu; // GPU resolves compact force offsets
            if(mode==4) m.firstRow=c.patches[j].firstRow=6*j;
            m.normalRestitution=m.material={};
        }
        if(reference && i>1)
        {
            c.sims=previous;
            std::copy(anchors.begin(),anchors.end(),c.cache.begin());
        }
        if(!visit(c)) return false;
        if(reference)
        {
            previous=c.sims;
            anchors.assign(c.cache.begin()+c.previousCount,c.cache.end());
        }
    }
    return true;
}
}
