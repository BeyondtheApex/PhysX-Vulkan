// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ArticulationCases.h"

namespace regression { namespace articulation {
struct ContactCases
{
    static constexpr uint32_t maximum=7;
    static constexpr float bounce=-.5f,bias=.75f;
    std::vector<physx::vk::TgsPrepBody> bodies;
    std::vector<LinkContact> properties;
    std::vector<physx::vk::TgsManifold> patches;
    std::vector<physx::vk::TgsFrictionCache> anchors;
    std::vector<physx::vk::TgsPoint> points;
    ContactCases(const Batch& b,bool oblique)
    {
        bodies.resize(3);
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
            m.slab=i%37;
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
    }
};
} }
