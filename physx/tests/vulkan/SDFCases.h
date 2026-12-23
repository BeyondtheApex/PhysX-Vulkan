// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFCook.h"
#include "../../source/vulkan/SDFData.h"
#include "mesh/GuTriangleMesh.h"
#include <vector>

namespace regression { namespace sdf {
using namespace physx;
constexpr unsigned count=2053,pairCount=6;
struct Cases
{
    vk::SdfPair pairs[pairCount];
    std::vector<vk::SdfTriangle> jobs;
    explicit Cases(unsigned slot) : jobs(count)
    {
        for(unsigned i=0;i<pairCount;++i)
        {
            const bool scaled=i>=3,reverse=i%3==2;
            pairs[i]={scaled ? PxVec3(1.25f,0.875f,1.125f) : PxVec3(1),0.04f,
                      scaled ? PxQuat(0.31f,PxVec3(0,0,1)) : PxQuat(PxIdentity),
                      reverse ? PxQuat(0.74f,PxVec3(0,1,0)) : PxQuat(PxIdentity),
                      reverse ? PxVec3(-0.125f,0,0.1f) : PxVec3(0),slot,i%3,i,{0,0}};
        }
        unsigned state=918271u;
        auto rnd=[&]() { state=state*1664525u+1013904223u; return float(state>>8)/8388608.f-1; };
        for(unsigned i=0;i<count;++i)
        {
            const unsigned pair=i%pairCount;
            const unsigned depth=pair%3==1 ? (i/6)%9 : 0;
            const unsigned sub=(depth<<26)|((i*1567u)&((1u<<(2*depth))-1));
            const float x=rnd(),y=rnd(),z=rnd();
            const PxVec3 center(x*1.45f,y*1.12f,z*0.93f);
            const float size=0.015625f+float(i%29)/64.f;
            const PxVec3 axis(rnd()*size,0.375f*size,size*0.25f);
            const PxVec3 other(-size*0.625f,rnd()*size,-size*0.125f);
            jobs[i]={center-axis,i,center+axis,sub,center+other,pair};
        }
        // Stationary centroid on the medial axis, strict cull boundary,
        // zero gradient and a large floor with opposite winding.
        jobs[0]={PxVec3(-0.125f,0,0),0,PxVec3(0.125f,-0.125f,0),0,PxVec3(0,0.125f,0),0};
        jobs[1]={PxVec3(-1,-1,-0.49f),1,PxVec3(0,1,-0.49f),0,PxVec3(1,-1,-0.49f),1};
        jobs[2]={jobs[1].a,2,jobs[1].c,0,jobs[1].b,1};
        jobs[3]={PxVec3(1.04f,-0.125f,0),3,PxVec3(1.04f,0,-0.125f),0,PxVec3(1.04f,0.125f,0.125f),0};
    }
};

// More than 256 concurrently refining parents and 128 scan groups. The
// large floor reaches the eighth level, with most of its branches culled.
inline void queueCases(Cases& cases,unsigned mode)
{
    auto& jobs=cases.jobs;
    jobs.resize(mode==0 ? 1031u : 149u);
    for(auto& t:jobs) t.sub=0;
    if(mode==0)
    {
        for(unsigned i=8;i<559;++i)
        {
            const float z=-0.4375f-float(i%9)/256;
            jobs[i]={PxVec3(-0.5f,-0.375f,z),i+131072,PxVec3(0.5f,-0.375f,z),0,
                     PxVec3(0,0.375f,z),1};
        }
        jobs[5]={PxVec3(-48,-48,-0.46875f),42,PxVec3(48,-48,-0.46875f),0,PxVec3(0,48,-0.46875f),1};
    }
}
} }
