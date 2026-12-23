// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <vector>
#include "../../source/vulkan/TgsBodyData.h"

namespace regression {
constexpr char referenceFormat[]="PhysX-4f5f4773/TGS/66";
using Vec = physx::vk::TgsVector;
struct Parameters
{
    uint32_t bodies, start, articulations, slabs, averageBase, outputBase, lanes;
};

struct Case
{
    Parameters p;
    std::vector<Vec> velocities;
    std::vector<uint32_t> refs, active;

    Case(uint32_t n, uint32_t slabs, uint32_t batches=1)
    {
        p={n,3,2,slabs,192*batches,192*batches+96*((n*slabs+31)/32),1};
        while(p.lanes<slabs && p.lanes<32) p.lanes*=2;
        const uint32_t total=n+p.start+p.articulations;
        velocities.resize(p.outputBase+3*total);
        refs.resize(n*slabs,0xffffffffu);
        active.resize(total*((slabs+31)/32),0);
        unsigned seed=n*1951+slabs;
        auto sample=[&]() {
            seed=1664525u*seed+1013904223u;
            return float(int(seed>>20)-2048)/64.0f;
        };
        for(auto& v:velocities) v={sample(),sample(),sample(),sample()};
        for(uint32_t i=0;i<n;++i)
        {
            if(i%7==0) continue; // no valid reference: velocity and masks must be left unchanged
            for(uint32_t s=0;s<slabs;++s)
            {
                if(i%3 && (i+s)%4==0) continue;
                refs[i*slabs+s]=i;
                active[i+p.start+(s/32)*total] |= 1u<<(s%32);
            }
        }
    }
};

constexpr uint32_t positionSteps=4;
struct BodyCase : Case
{
    std::vector<physx::vk::TgsBodyData> bodies;
    Vec accelerationStep={0.125f,-9.8125f,0.5f,1.0f/64};
    float invDt=16.0f;
    // Separate input batches from precomputed constraint output in the averaging region.
    // Reverse the slot order to detect any assumption of a contiguous scatter.
    BodyCase(uint32_t n,uint32_t slabs,bool realtime=false,uint32_t batches=0)
        : Case(n,slabs,batches ? batches : (n*slabs+63)/64), bodies(n+p.start)
    {
        if(realtime)
        {
            accelerationStep={0,-9.81f,0,1.0f/240};
            invDt=60;
        }
        for(uint32_t i=0;i<n*slabs;++i)
        {
            if(refs[i]==0xffffffffu) continue;
            uint32_t j=n*slabs-1-i;
            refs[i]=96*(j/32)+(j%32);
        }
        for(uint32_t i=0;i<n+p.start;++i)
        {
            auto& b=bodies[i];
            b.linear=velocities[i];
            b.angular=velocities[i+1];
            if(i%11==0) b.angular={};
            b.rotation=(i%2) ? Vec{0.5f,-0.5f,0.5f,0.5f} : Vec{0,0,0,1};
            b.deltaScale={1,-2,0.125f,float(i%5)*0.5f};
            b.inertia0={1,0,0,0};
            b.inertia1={0,0.5f,0,0};
            b.inertia2={0,0,2,0};
            if(i%4==1) b.inertia2={};
            if(i%4==2) { b.inertia0.y=0.5f; b.inertia1.x=0.5f; }
            if(i%3) b.externalLinear={1,0.25f,-3,0};
            if(i%5) b.externalAngular={-2,1,0.5f,0};
            b.locks=(i*19)%64;
            b.disableGravity=(i%3)==0;
            b.motionLinear=b.motionAngular={-17,5,4,42};
        }
    }
};
constexpr uint32_t bodyCounts[]={1,2,17,31,32,33,126,129};
constexpr uint32_t bodyPartitions[]={1,3,8,31,32,33,65};
constexpr uint32_t sizes[]={1,2,3,7,17,31,32,33,129};
constexpr uint32_t partitions[]={1,2,3,4,5,8,13,16,23,31,32,33,63,64,65};

template<typename Visitor> bool visitBodies(Visitor&& visit)
{
    for(bool realtime:{false,true})
        for(auto n:bodyCounts)
            for(auto s:bodyPartitions)
                for(bool velocity:{false,true})
                {
                    BodyCase c(n,s,realtime);
                    if(!visit(c,velocity)) return false;
                }
    return true;
}
} // namespace regression
