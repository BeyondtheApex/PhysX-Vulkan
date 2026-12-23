// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFMeshCases.h"

namespace regression { namespace sdf {
struct PatchCases
{
    static constexpr unsigned managers=35;
    vk::SdfFrame frames[managers];
    std::vector<vk::SdfHit> hits;
    void add(unsigned pair,unsigned ordinal,PxVec3 p,float depth,PxVec3 n)
    {
        hits.push_back({unsigned(hits.size()),0,ordinal,pair,{p,depth,n,3}});
        hits.back().setOrdinal(ordinal);
        ++frames[pair].roots.count;
    }
    explicit PatchCases(bool dense)
    {
        const PxVec3 up(0,0,1);
        unsigned random=124321;
        auto rnd=[&]() { random=1664525u*random+1013904223u; return float(random>>8)/8388608.f-1; };
        for(unsigned i=0;i<managers;++i)
        {
            frames[i]={PxQuat(PxIdentity),PxVec3(0),i%2,5*i+1,7*i,4*i+3,i,
                       {i,1},{unsigned(hits.size()),0}};
            if(i==0)
            {
                // 128 distinct normals in separate batches. Nearby normals
                // have a loose match without an existing strict match.
                for(unsigned k=0;k<128;++k)
                {
                    float angle=PxTwoPi*(float(k)/129.f);
                    add(i,1024*k+(k*7)%1024,PxVec3(float(k),0,0),-0.125f,PxVec3(PxCos(angle),PxSin(angle),0));
                }
            }
            else if(i==1)
            {
                for(unsigned k=0;k<(dense ? 3211u : 33u);++k)
                {
                    const float x=rnd(),y=rnd(),z=rnd();
                    add(i,k,PxVec3(x,y,z),-0.125f+0.0125f*rnd(),up);
                }
            }
            else if(i==2)
            {
                // Coincident projected anchors, uneven depths and ties.
                for(unsigned k=0;k<97;++k)
                    add(i,3*k,PxVec3(1,1,float(k)),float(k%5)*-0.001f,up);
            }
            else if(i==3)
            {
                add(i,0,PxVec3(0),-0.3f,up);
                const float values[]={0.85f-0x1p-24f,0.85f,0.85f+0x1p-24f,0.9995f-0x1p-24f,
                                      0.9995f,0.9995f+0x1p-24f};
                for(unsigned k=0;k<6;++k)
                {
                    float v=values[k];
                    add(i,1024+k*32,PxVec3(float(k),0,0),-0.1f,PxVec3(PxSqrt(1-v*v),0,v));
                }
            }
            else if(i%5)
            {
                for(unsigned k=0;k<(dense ? 79u : i);++k)
                    add(i,17*k,PxVec3(float(k%7),float(k/7),0),-float(k%8)*0.00001f,
                        k%3==0 ? up : PxVec3(1,0,0));
            }
        }
    }
};
} }
