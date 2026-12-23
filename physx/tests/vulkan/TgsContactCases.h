// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsCases.h"
#include "../../source/vulkan/TgsContactData.h"
#include "../../source/vulkan/TgsJointData.h"
#include "../../source/vulkan/TgsPrepData.h"
#include "PxConstraintDesc.h"
#include "PxConstraint.h"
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
    uint32_t jointBatches=0,jointFirst=0;
    bool jointBatch(uint32_t i) const { return i>=jointFirst && i-jointFirst<jointBatches; }
    bool preciseCone=false;
    std::vector<physx::vk::TgsPrepBody> jointFrames;
    std::vector<physx::vk::TgsJointInput> jointInputs;
    std::vector<physx::Px1DConstraint> jointSource;
    float jointBias=0.625f,jointScale=1.5f;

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

// Replace a prefix of entire batches so the original CUDA block solver
// processes the same ordered graph, including transitions to contact rows.
inline void addJoints(ContactCase& c,uint32_t batches)
{
    using namespace physx::vk;
    using H=TgsJointHeader;
    using R=TgsJointRow;
    c.jointBatches=batches;
    std::vector<TgsContactRow> arena;
    for(uint32_t i=0;i<c.patches.size();++i)
    {
        auto& p=c.patches[i];
        if(p.bodyA==0xffffffffu) continue;
        const uint32_t first=uint32_t(arena.size());
        if(i>=batches*32)
        {
            auto it=c.rows.begin()+p.firstRow;
            arena.insert(arena.end(),it,it+p.normalCount+p.frictionCount);
            p.firstRow=first;
            continue;
        }
        H h={};
        h.bodyA=p.bodyA; h.bodyB=p.bodyB; h.slab=p.slab;
        h.outA=p.outA; h.outB=p.outB; h.firstRow=first;
        h.flags=H::Joint|(i%3!=1 ? uint32_t(H::Breakable) : 0u);
        h.count=i==0 ? 6 : (i*13)%21;
        h.units=H::storage(h.count);
        h.axisCount=i%4;
        const bool inert=i%19==7;
        h.anchorA={0.125f,0.25f,-0.125f,inert ? 0.f : 0.5f};
        h.anchorB={-0.25f,0,0.125f,inert ? 0.f : 1.f};
        h.scales={inert ? 0.f : 0.5f,inert ? 0.f : 1.f,i%2 ? 4.f : 0.125f,i%5 ? 0.25f : 4.f};
        std::memcpy(&p,&h,sizeof(h));
        arena.resize(first+h.units);
        auto* dst=reinterpret_cast<char*>(arena.data()+first);
        TgsJointBasis basis={};
        Vec axes[]={{1,0,0,0},{0,1,0,0},{0,0,1,0}};
        for(uint32_t k=0;k<h.axisCount;++k)
        {
            basis.a[k]=basis.b[k]=axes[k];
            basis.a[k].w=0.5f;
            basis.b[k].w=0.00390625f;
        }
        std::memcpy(dst,&basis,sizeof(basis));
        for(uint32_t k=0;k<h.count;++k)
        {
            R r={};
            const uint32_t kind=(k+i)%8;
            const bool spring=kind==4;
            const bool angular=k<h.axisCount || kind==6;
            Vec axis=axes[k%3];
            if(angular) r.angularA=r.angularB=axis;
            else r.linearA=r.linearB=axis;
            r.linearA.w=kind%2 ? -0.25f : 0.125f;
            r.linearB.w=kind==7 ? 0.f : -8.f;
            r.angularA.w=spring ? -0.00390625f : -1.f;
            r.angularB.w=kind==5 ? 0.5f : 0.f;
            r.maxBias=kind%3 ? 2.f : 0.0625f;
            r.angularErrorScale=angular ? 1.f : 0.f;
            r.lower=kind==3 ? 0.f : -2.f;
            r.upper=kind==2 ? 0.25f : 2.f;
            if(kind!=7) r.flags|=R::OutputForce;
            if(kind==1) r.flags|=R::KeepBias;
            if(kind==3) r.flags|=R::Inequality;
            if(spring) r.flags|=R::Spring;
            if(!angular && h.axisCount) r.flags|=R::OrthoTarget;
            std::memcpy(dst+sizeof(basis)+k*sizeof(r),&r,sizeof(r));
        }
        auto& body=c.bodies[p.bodyA];
        body.inertia0={1,0.125f,0,0};
        body.inertia1={0.125f,0.75f,0,0};
        body.inertia2={0,0,0.5f,0};
    }
    c.rows.swap(arena);
}

#include "TgsJointPrepCases.h"

template<typename Visitor> bool visitJoints(Visitor&& visit)
{
    for(uint32_t pos:{1u,2u,3u,4u})
    {
        ContactCase c(31,33,3,true,true,pos,0,true);
        c.accelerationStep.w=1.0f/240;
        addJoints(c,c.ends[1]);
        if(!visit(c)) return false;
    }
    for(uint32_t n:{1u,31u,32u,33u,129u})
    for(uint32_t slabs:{1u,3u,33u})
    for(uint32_t mode:{0u,1u,2u})
    {
        ContactCase c(n,slabs,mode==2 ? 3 : 1,true,true,mode==1 ? 1 : 4,mode==0 ? 0 : 2,mode!=1);
        addJoints(c,mode==2 ? c.ends[1] : c.ends.back());
        if(!visit(c)) return false;
    }
    return true;
}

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
