// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsPrepCases.h"

namespace regression {
// The reference runner transposes this compact body-major list to CUDA
// batches and masks. Vulkan receives a random permutation plus ordinals.
struct StaticCase : PrepCase
{
    StaticCase(uint32_t pairs,bool mixed,uint32_t width,uint32_t maxContacts,bool moving)
        : PrepCase(pairs,mixed ? 3 : 1,mixed ? 2 : 1,true,false)
    {
        staticWidth=width;
        if(!mixed)
        {
            ends.clear(); links.clear(); starts.clear();
            patches.clear(); manifolds.clear(); points.clear(); rows.clear();
            p.averageBase=0;
            p.outputBase=96*((p.bodies+31)/32);
            velocities.resize(p.outputBase+3*(p.start+p.bodies+p.articulations));
            std::fill(refs.begin(),refs.end(),0xffffffffu);
        }
        for(uint32_t id=0;id<p.start;++id)
        {
            auto& f=frames[id];
            auto& b=bodies[id];
            f.position={0,-0.5f,0,0};
            f.maxImpulse=64;
            f.angularClamp.w=-8;
            f.kinematic=id!=0;
            if(id==1) f.linearMass={0.25f,0.125f,0,0};
            if(id==2) f.angularClamp={0,0.5f,0.25f,-8};
            b.linear=f.linearMass;
            b.angular=f.angularClamp;
            b.inertia0=b.inertia1=b.inertia2={};
            b.rotation={0,0,0,1};
            b.deltaScale={};
            b.locks=0;
        }
        for(uint32_t i=0;i<p.bodies;++i)
        {
            const uint32_t n=i ? (i*13+3)%(maxContacts+1) : maxContacts;
            staticCounts.push_back(n);
            for(uint32_t j=0;j<n;++j)
            {
                physx::vk::TgsManifold m={};
                m.bodyA=p.start+i;
                m.bodyB=moving ? (j+i+1)%3 : 0;
                m.partition=0xffffffffu;
                m.entry=j;
                m.count=(j%5==2) ? 2 : 1;
                m.firstPoint=m.writeback=uint32_t(points.size());
                m.firstRow=uint32_t(rows.size());
                m.patchIndex=uint32_t(patches.size())+3;
                m.normalRestitution={0,1,0,j%3==1 ? 0.25f : 0};
                m.material={0,0.75f,0.375f,0};
                m.scales={1,1,1,1};
                m.torsionRadius=0.25f;
                m.minRadius=0.125f;
                if(j%4==1) m.flags=6;
                for(uint32_t k=0;k<m.count;++k)
                {
                    const float x=float(int(j%3)-1+int(k)*2)*0.125f;
                    points.push_back({{x,0,0,-0.015625f},{m.flags ? 0.125f : 0.f,0,0,16}});
                }
                physx::vk::TgsContactPatch h={};
                h.bodyA=m.bodyA; h.bodyB=m.bodyB;
                h.slab=0xffffffffu;
                h.flags=m.flags; h.firstRow=m.firstRow;
                h.normalCount=m.count; h.frictionCount=4;
                manifolds.push_back(m);
                patches.push_back(h);
                rows.resize(rows.size()+m.count+4);
            }
        }
        cache.resize(patches.size());
        report.resize(points.size()+(patches.size()+3)*13);
    }
};

// Body-major input is only the expected output order. The Vulkan driver
// shuffles manifolds before upload and discards row offsets and destinations.
inline void addStaticJoints(StaticCase& c,bool moving)
{
    using namespace physx;
    const unsigned dynamic=c.p.averageBase/192*32;
    auto old=c.patches;
    auto oldInputs=c.manifolds;
    c.patches.resize(dynamic);
    c.manifolds.resize(dynamic);
    unsigned next=dynamic;
    for(unsigned b=0;b<c.p.bodies;b++)
    {
        const unsigned count=b ? (b*7+1)%(c.staticWidth+4) : c.staticWidth+1;
        c.staticJointCounts.push_back(count);
        for(unsigned j=0;j<count;j++)
        {
            vk::TgsJointHeader h={};
            h.bodyA=c.p.start+b;
            h.bodyB=moving ? (j+2*b+1)%3 : 0;
            h.slab=0xffffffffu;
            h.flags=vk::TgsJointHeader::Joint;
            h.broken=uint32_t(c.jointInputs.size());
            h.count=h.broken ? (h.broken*13)%21 : 20;
            h.firstRow=uint32_t(c.rows.size());
            h.units=h.storage(h.count);
            c.rows.resize(c.rows.size()+h.units);
            c.jointInputs.emplace_back();
            fillJoint(c,h,h.broken,(b+j)%4);
            vk::TgsManifold m={};
            m.bodyA=h.bodyA; m.bodyB=h.bodyB; m.partition=h.slab;
            m.entry=j; m.flags=h.flags; m.count=h.count; m.jointIndex=h.broken;
            c.manifolds.push_back(m);
            c.patches.emplace_back();
            std::memcpy(&c.patches.back(),&h,sizeof(h));
        }
        for(unsigned j=0;j<c.staticCounts[b];j++,next++)
        {
            c.patches.push_back(old[next]);
            c.manifolds.push_back(oldInputs[next]);
        }
    }
    c.cache.resize(c.patches.size());
    c.report.resize(c.points.size()+(c.patches.size()+3)*13);
}

template<typename Visitor> bool visitStaticJoints(Visitor&& visit)
{
    for(bool mixed:{false,true})
    for(bool moving:{false,true})
    for(unsigned pairs:{1u,17u,65u})
    for(unsigned width:{1u,3u,16u})
    {
        StaticCase c(pairs,mixed,width,width+2,moving);
        addStaticJoints(c,moving);
        if(!visit(c)) return false;
    }
    return true;
}

template<typename Visitor> bool visitStatic(Visitor&& visit,bool cudaReference)
{
    for(bool mixed:{false,true})
        for(bool moving:{false,true})
            for(uint32_t pairs:{1u,17u,65u})
                for(uint32_t width:{1u,2u,3u,16u})
                {
                    StaticCase c(pairs,mixed,width,width==16 ? 17 : 5,moving);
                    if(!visit(c)) return false;
                }
    // Persist compact history while input order changes. One set of bodies
    // follows a moving platform, which separates at frame four.
    std::vector<physx::vk::TgsFrictionCache> previous;
    for(unsigned frame=1;frame<=8;++frame)
    {
        StaticCase c(32,false,16,1,true);
        c.historyStep=frame;
        c.previousCount=uint32_t(c.patches.size());
        if(c.previousCount!=32) return false;
        c.cache.resize(2*c.previousCount);
        if(cudaReference && frame>1) std::copy(previous.begin(),previous.end(),c.cache.begin());
        c.frames[1].position.x+=float(frame)/256;
        if(frame==4) c.frames[1].position.y-=0.0625f;
        for(uint32_t i=0;i<c.previousCount;++i)
        {
            auto& m=c.manifolds[i];
            m.firstPrevious=i;
            m.previousCount=frame>1 ? 1 : 0;
            c.indices.push_back(i);
            c.frames[m.bodyA].linearMass.x=c.bodies[m.bodyA].linear.x=c.frames[m.bodyB].linearMass.x;
            c.frames[m.bodyA].angularClamp.y=c.bodies[m.bodyA].angular.y=0;
            c.frames[m.bodyA].position.x=c.points[m.firstPoint].positionSeparation.x=c.frames[m.bodyB].position.x;
        }
        if(!visit(c)) return false;
        if(cudaReference) previous.assign(c.cache.begin()+c.previousCount,c.cache.end());
    }
    return true;
}
}
