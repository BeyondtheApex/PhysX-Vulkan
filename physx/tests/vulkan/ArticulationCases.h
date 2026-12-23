// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../source/vulkan/ArticulationData.h"
#include <vector>
#include <cmath>

namespace regression { namespace articulation {
using namespace physx::vk::articulation;
using physx::vk::articulation::Vec;
struct Batch
{
    std::vector<Tree> trees;
    std::vector<Link> links;
    std::vector<Dof> dofs;
    Vec gravityDt;
    bool substeps,local;
    explicit Batch(uint32_t mode) : gravityDt{0.75f,-9.81f,-1.25f,mode<2?1.f/60.f:1.f/120.f},substeps((mode&1)!=0),local(mode>=4)
    {
        uint32_t seed=7903;
        auto number=[&](){ seed=1664525u*seed+1013904223u; return float(int(seed>>16)-32768)/32768.f; };
        auto vector=[&](float scale)->Vec { return {number()*scale,number()*scale,number()*scale,0}; };
        const uint32_t counts[]={1,2,3,7,31,32,33,64,127,128,129,255};
        for(uint32_t a=0;a<(mode%4<2?67u:3u);++a)
        {
            Tree t={uint32_t(links.size()),mode%4<2?counts[a%12]:a+1,uint32_t(dofs.size()),0};
            for(uint32_t i=0;i<t.count;++i)
            {
                const uint32_t k=uint32_t(links.size());
                Link b={};
                b.tree=a;
                b.parent=i==0?k:(a%3==0?k-1:(a%3==1?t.first:t.first+(i-1)/2));
                b.dof=uint32_t(dofs.size());
                b.dofs=i && mode%4<2?k%4:0;
                b.flags=(k%3?0:DisableGravity)|(a%4?HasAcceleration:0)|(k%2?RetainAcceleration:0);
                b.position=vector(8);
                // Unit quaternions, including rotations with all four components nonzero.
                b.rotation=k%4==0?Vec{0,0,0,1}:k%4==1?Vec{.5f,-.5f,.5f,-.5f}:
                    k%4==2?Vec{0,.6f,0,.8f}:Vec{.36f,-.48f,.64f,.48f};
                b.inverseInertiaMass={k%5?1.25f:0.f,.25f+float(k%9),2.f,i==0 && t.count>1?0.f:1.f+float(k%7)*.25f};
                b.angular=vector(k%11==0?0.f:k%19==0?110.f:3.f);
                b.linear=vector(6);
                b.rw=vector(1);
                b.externalLinear=vector(4);
                b.externalAngular=vector(3);
                b.dampingLimits={k%3?.125f:0.f,k%5?.75f:0.f,k%7?1000.f:4.f,k%9?1.e6f:2.f};
                if(k%71==0) b.dampingLimits={145.f,165.f,0.f,0.f};
                if(a>=32)
                {
                    Vec q=vector(1);
                    q.w=number();
                    const float s=1.f/std::sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w);
                    b.rotation={q.x*s,q.y*s,q.z*s,q.w*s};
                    b.inverseInertiaMass={1.01f+number(),2.1f+number(),.51f+.5f*number(),1.05f+number()};
                    b.dampingLimits={1.1f+number(),1.3f+number(),22+16*number(),5+4*number()};
                }
                for(uint32_t j=0;j<b.dofs;++j)
                {
                    Dof d={vector(1),vector(2)};
                    d.angularSpeed.w=number()*5;
                    if(local)
                    {
                        d.linear.w=a%5==0?10.f:a%5==1?0.f:1.25f+.5f*number();
                        if(k%11==0) d.angularSpeed.w=0;
                    }
                    dofs.push_back(d);
                }
                t.dofs+=b.dofs;
                links.push_back(b);
            }
            trees.push_back(t);
        }
    }
};
} }
