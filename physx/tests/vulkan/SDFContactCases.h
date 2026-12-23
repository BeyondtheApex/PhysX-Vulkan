// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFMeshCases.h"
#include "../../source/vulkan/PrimitiveData.h"

namespace regression { namespace sdf {
constexpr unsigned materialSlots=256;
inline vk::PrimitiveMaterial surfaceMaterial(unsigned i)
{
    // All four combine modes, compliant contacts of both types and the
    // friction-disable path. Dyadic inputs keep the replay independent
    // of host contraction settings.
    return {float(1+i%9)/16.f,float(2+i%13)/16.f,
            i%3 ? float(i%8)/8.f : -float(i%7+1),float(i%5)/4.f,
            (i%7==0 ? 1u : 0u)|(i%5==0 ? 2u : 0u)|(i%6==0 ? 16u : 0u),
            i%4,(i/4)%4,(i/16)%4};
}

struct ReportCases
{
    static constexpr unsigned managers=259;
    vk::SdfFrame frames[managers];
    std::vector<vk::SdfHit> hits;
    ReportCases()
    {
        for(unsigned i=0;i<managers;++i)
        {
            const unsigned flags=(i%3)|((i%8)<<2),previous=(i%4);
            const PxVec3 p(float(i%16)/8.f,-0.375f,1.25f);
            const PxQuat q((i&2) ? PxQuat(0.5f,0.5f,0.5f,0.5f) : PxQuat(PxIdentity));
            const unsigned n=i==managers-1 ? 128*6 : i%5;
            frames[i]={q,p,i%2,1003+i*31,i%256,(i*11+13)%256,(flags<<16)|(previous<<8),
                       {i,1},{unsigned(hits.size()),n}};
            for(unsigned j=0;j<n;++j)
            {
                if(i==managers-1)
                {
                    // Six different anchors per patch, with starts beyond
                    // byte range in the final partial scan group.
                    const float angle=PxTwoPi*(float(j/6)/129.f);
                    const PxVec3 normal(PxCos(angle),PxSin(angle),0);
                    const PxVec3 point=PxVec3(-normal.y,normal.x,0)*float(j%3)+PxVec3(0,0,float((j%6)/3));
                    hits.push_back({unsigned(hits.size()),0,j,i,{point,-0.125f,normal,3}});
                    hits.back().setOrdinal(1024*(j/6)+j%6);
                    continue;
                }
                const PxVec3 point(float(j)/8.f,-float(i%7)/16.f,0.75f);
                const PxVec3 normal=j%2 ? PxVec3(1,0,0) : PxVec3(0,1,0);
                hits.push_back({unsigned(hits.size()),0,j,i,{point,-float(j+1)/32.f,normal,3}});
                hits.back().setOrdinal(3*j);
            }
        }
    }
};
} }
