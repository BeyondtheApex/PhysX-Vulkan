// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsCases.h"
#include "../../source/vulkan/TgsContactData.h"
#include <algorithm>
#include <cstring>

namespace regression {
struct ContactCase : BodyCase
{
    std::vector<uint32_t> ends;
    std::vector<physx::vk::TgsContactPatch> patches;
    std::vector<physx::vk::TgsContactRow> rows;
    std::vector<uint32_t> marked;
    // First patch uses one normal, a tangent pair and torsion. Trace every
    // impulse before the next TGS iteration overwrites the previous values.
    std::vector<float> history;
    uint32_t positions, velocitiesCount;
    bool substepForces;

    uint32_t destination(uint32_t body,uint32_t slab) const
    {
        const uint32_t key=(body-p.start)*p.slabs+slab;
        return p.averageBase+96*(key/32)+key%32;
    }

    ContactCase(uint32_t pairs,uint32_t slabs,uint32_t partitionCount,bool realtime,bool coupled=false,
                uint32_t pos=positionSteps,uint32_t vel=1,bool forces=true)
        : BodyCase(2*pairs,slabs,realtime,((pairs+31)/32)*slabs*partitionCount),
          patches(p.averageBase/192*32), marked(active.size()*(pos+vel)),history(4*(pos+vel)),
          positions(pos),velocitiesCount(vel),substepForces(forces)
    {
        accelerationStep.w=1.0f/(invDt*float(positions));
        std::fill(active.begin(),active.end(),0u);
        std::fill(refs.begin(),refs.end(),0xffffffffu);
        for(auto& patch:patches) patch.bodyA=0xffffffffu;
        for(uint32_t i=p.start;i<p.start+p.bodies;++i)
        {
            auto& b=bodies[i];
            const bool a=(i-p.start)%2==0;
            b.linear={a ? 1.5f : 0.0f,a ? -2.0f : 0.25f,a ? -0.5f : 0.25f,0};
            b.angular={0,a ? 0.5f : -0.25f,0,0};
            b.deltaScale={0,0,0,1};
            b.externalLinear=b.externalAngular={};
            b.inertia0={1,0,0,0}; b.inertia1={0,1,0,0}; b.inertia2={0,0,1,0};
            b.locks=b.disableGravity=0;
        }
        const uint32_t tiles=(pairs+31)/32;
        for(uint32_t k=0;k<partitionCount;++k)
        {
            ends.push_back((k+1)*tiles*slabs);
            for(uint32_t s=0;s<slabs;++s)
            for(uint32_t i=0;i<pairs;++i)
            {
                const uint32_t batch=(k*slabs+s)*tiles+i/32;
                const uint32_t lane=i%32;
                auto& h=patches[batch*32+lane];
                // A cycle across different pairs forces cross-batch dependencies.
                // In partition k, A[i] contacts B[(i+k)%pairs].
                const uint32_t a=p.start+2*i,b=p.start+2*((i+(coupled ? k : 0))%pairs)+1;
                h.bodyA=a; h.bodyB=b; h.slab=s;
                if(!k)
                {
                    refs[2*i*slabs+s]=batch*192+lane;
                    refs[(2*i+1)*slabs+s]=batch*192+lane+96;
                }
                const uint32_t next=((k+1)*slabs+s)*tiles;
                const uint32_t other=coupled ? (pairs+i-1)%pairs : i;
                h.outA=k+1<partitionCount ? (next+i/32)*192+lane : destination(a,s);
                h.outB=k+1<partitionCount ? (next+other/32)*192+other%32+96 : destination(b,s);
                const uint32_t kind=(i+s+k)%9;
                h.flags=kind==4 ? 16u : 0u;
                h.normalCount=kind==8 ? 0u : 1u+kind%3;
                h.frictionCount=kind==1 || !h.normalCount ? 0u : kind==2 ? 4u : kind==5 ? 2u : 3u;
                h.firstRow=uint32_t(rows.size());
                h.mass={0.5f,0.5f,1,1};
                h.normal={0,1,0,kind==5 ? 2.0f : 0.25f};
                h.tangent0={1,0,0,0.125f};
                h.tangent1={0,0,1,0.25f};
                h.bias={-8,kind==3 || kind==4 ? -0.5f : 0.0f,0.75f,8};
                for(uint32_t j=0;j<h.normalCount;++j)
                {
                    physx::vk::TgsContactRow row={};
                    row.ra={0,0,j%2 ? -0.5f : 0.5f,0.25f};
                    row.rb={0,0,0.5f,kind==2 ? 0.25f : 0.0f};
                    row.responseA=row.responseB=kind==7 ? 0.0f : 0.75f;
                    row.separation=kind==6 ? 0.5f : -0.03125f*float(j+1);
                    row.maxImpulse=kind==1 ? 0.125f : 128;
                    row.bias=-16;
                    rows.push_back(row);
                }
                for(uint32_t j=0;j<h.frictionCount;++j)
                {
                    physx::vk::TgsContactRow row={};
                    if(j==2 && h.frictionCount==3)
                    {
                        row.ra=row.rb={0,1,0,0};
                        row.responseA=row.responseB=1;
                    }
                    else
                    {
                        row.ra=j%2 ? Vec{0.5f,0,0,0} : Vec{0,0,-0.5f,0.03125f};
                        row.rb=row.ra;
                        row.rb.w=kind==5 ? 0.125f : 0.0f;
                        row.responseA=row.responseB=0.75f;
                    }
                    rows.push_back(row);
                }
            }
        }
    }

    std::vector<char> pack() const
    {
        const size_t offset=patches.size()*sizeof(patches[0]);
        const size_t bytes=rows.size()*sizeof(rows[0]);
        std::vector<char> buffer(offset+bytes);
        std::memcpy(buffer.data(),patches.data(),offset);
        if(bytes) std::memcpy(buffer.data()+offset,rows.data(),bytes);
        return buffer;
    }
};

template<typename Visitor> bool visitContacts(Visitor&& visit)
{
    for(bool realtime:{false,true})
        for(uint32_t n:{1u,9u,31u,32u,33u,129u})
            for(uint32_t slabs:{1u,2u,3u,33u})
                for(uint32_t parts:{1u,2u})
                {
                    ContactCase c(n,slabs,parts,realtime);
                    if(!visit(c)) return false;
                }
    for(uint32_t n:{3u,17u,33u,65u})
        for(uint32_t slabs:{1u,2u,5u,33u})
        {
            ContactCase c(n,slabs,3,true,true);
            if(!visit(c)) return false;
        }
    for(uint32_t pos:{1u,2u,8u})
        for(uint32_t vel:{0u,2u,4u})
            for(bool forces:{false,true})
            {
                ContactCase c(17,2,2,true,true,pos,vel,forces);
                if(!visit(c)) return false;
            }
    return true;
}
} // namespace regression
