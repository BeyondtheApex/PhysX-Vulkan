// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsContactCases.h"
#include "../../source/vulkan/TgsPrepData.h"

namespace regression {
struct PrepCase : ContactCase
{
    struct Link { uint32_t body, current, successor, entry, second, endpoint; };
    std::vector<Link> links;
    std::vector<uint32_t> starts;
    std::vector<physx::vk::TgsPrepBody> frames;
    std::vector<physx::vk::TgsManifold> manifolds;
    std::vector<physx::vk::TgsPoint> points;
    std::vector<uint32_t> indices;
    std::vector<physx::vk::TgsFrictionCache> cache;
    std::vector<float> report;
    uint32_t previousCount;
    unsigned historyStep=0;
    uint32_t staticWidth=0;
    std::vector<uint32_t> staticCounts,staticJointCounts;
    float bounce=-1,offset=0.015625f,correlation=0.03125f,bias=0.75f;

    PrepCase(uint32_t pairs,uint32_t slabs,uint32_t parts,bool realtime,bool reuse)
        : ContactCase(pairs,slabs,parts,realtime,true),frames(bodies.size()),manifolds(patches.size()),
          previousCount(reuse ? uint32_t(patches.size())*2 : 0)
    {
        cache.resize(previousCount+patches.size());
        rows.clear();
        for(auto& f:frames) f.rotation={0,0,0,1};
        for(uint32_t i=p.start;i<frames.size();++i)
        {
            const bool a=(i-p.start)%2==0;
            const uint32_t pair=(i-p.start)/2;
            auto& body=bodies[i];
            auto& f=frames[i];
            f.position={0,a ? 0.5f : -0.5f,0,0};
            f.rotation=pair%7==3 ? Vec{0,1,0,0} : Vec{0,0,0,1};
            body.linear.z=0;
            body.linear.x=a && pair%4!=2 ? 1.5f : 0.f;
            f.linearMass=body.linear;
            f.linearMass.w=a ? 0.5f : 1.f;
            f.angularClamp=body.angular;
            f.angularClamp.w=a ? -4.f : -8.f;
            f.maxImpulse=a ? 32.f : 16.f;
            f.slop=a ? 0.001f : 0.0001f;
            f.inertia0=body.inertia0={0.5f,0,0,0};
            f.inertia1=body.inertia1;
            f.inertia2=body.inertia2={0,0,2,0};
            body.rotation={0,0,0,1};
        }
        for(uint32_t i=0;i<patches.size();++i)
        {
            auto& m=manifolds[i];
            auto& h=patches[i];
            m.bodyA=h.bodyA;
            if(m.bodyA==0xffffffffu) continue;
            m.bodyB=h.bodyB;
            m.slab=h.slab;
            m.outA=h.outA;
            m.outB=h.outB;
            m.firstPoint=uint32_t(points.size());
            m.firstRow=uint32_t(rows.size());
            m.patchIndex=i+3;
            m.writeback=m.firstPoint;
            const unsigned kind=i%16;
            m.count=kind==15 ? 0 : kind==13 ? 7 : kind==1 || kind==7 || kind==11 ? 3 : 1;
            m.flags=kind==1 ? 6 : kind==2 ? 8 : kind==3 ? 4 : kind==5 ? 16 : 0;
            m.scales=kind==9 ? Vec{1,0.5f,0.25f,1} : Vec{1,1,1,1};
            m.normalRestitution={0,1,0,kind==4 || kind==5 ? -16.f : kind==6 ? 0.5f : 0.f};
            if(kind==14) m.normalRestitution={1,0,0,0};
            m.material={kind==9 ? 0.0078125f : 0.f,0.75f,0.375f,2.f};
            m.torsionRadius=0.25f;
            m.minRadius=0.125f;
            for(uint32_t j=0;j<m.count;++j)
            {
                const float x=kind==8 ? 0.0005f : float(int(j)-1)*0.125f;
                const float sep=kind==10 ? 0.125f : kind==12 ? 0.00390625f : -0.015625f;
                points.push_back({{x,0,0,sep},{kind==1 ? float(j)*0.125f : 0,0,0,kind==9 ? 0.25f : 64.f}});
            }
            if(reuse)
            {
                m.firstPrevious=uint32_t(indices.size());
                m.previousCount=2;
                indices.push_back(i);
                indices.push_back(i+uint32_t(patches.size()));
                cache[i].broken=1;
                auto& prev=cache[i+patches.size()];
                prev.normalA=prev.normalB={0,1,0,0};
                prev.count=kind==7 || kind==13 ? 2 : 1;
                prev.localA[0]={-0.125f,-0.5f,0,0};
                prev.localB[0]={-0.109375f,kind==8 ? 0.625f : 0.5f,0,0};
                prev.localA[1]={0.125f,-0.5f,0,0};
                prev.localB[1]={0.125f,0.5f,0,0};
                if(kind==11) prev.broken=1;
            }
            // Reserve room for up to two friction anchors. No rows or
            // coefficients are computed by this host-side allocation step.
            h={};
            h.bodyA=m.bodyA; h.bodyB=m.bodyB; h.slab=m.slab;
            h.outA=m.outA; h.outB=m.outB;
            h.flags=m.flags; h.firstRow=m.firstRow;
            h.normalCount=m.count; h.frictionCount=4;
            rows.resize(rows.size()+m.count+4);
        }
        report.resize(points.size()+(patches.size()+3)*13,0);
        buildLinks();
    }

    // Model the upstream incremental partitioner's per-body circular lists
    // in true partition order, independent of the Vulkan reverse traversal.
    void buildLinks()
    {
        struct Edge { uint32_t partition,entry,lane,side; };
        const uint32_t width=uint32_t(ends.size());
        const uint32_t n=width*p.slabs;
        std::vector<std::vector<Edge>> rings(((n+31)/32)*p.bodies);
        std::vector<uint32_t> counts(n);
        starts.assign(n,0);
        links.clear();
        std::fill(refs.begin(),refs.end(),0xffffffffu);
        for(uint32_t k=0;k<width;++k)
        for(uint32_t i=k ? ends[k-1]*32 : 0;i<ends[k]*32;++i)
        {
            const auto& m=manifolds[i];
            if(m.bodyA==0xffffffffu) continue;
            const uint32_t part=m.slab*width+k;
            const uint32_t index=counts[part]++;
            if(!index) starts[part]=i/32;
            for(uint32_t side=0;side<2;++side)
            {
                const uint32_t body=(side ? m.bodyB : m.bodyA)-p.start;
                rings[part/32*p.bodies+body].push_back({part,index,i,side});
            }
        }
        for(size_t r=0;r<rings.size();++r)
        {
            auto& ring=rings[r];
            std::sort(ring.begin(),ring.end(),[](Edge a,Edge b){return a.partition<b.partition;});
            for(size_t i=0;i<ring.size();++i)
            {
                const auto a=ring[i],b=ring[(i+1)%ring.size()];
                const uint32_t body=p.start+uint32_t(r%p.bodies);
                links.push_back({body,a.partition,b.partition,b.entry,b.side,a.lane*2+a.side});
                uint32_t dst=(b.lane/32)*192+b.lane%32+b.side*96;
                if(b.partition<=a.partition || a.partition/width!=b.partition/width)
                {
                    refs[(body-p.start)*p.slabs+b.partition/width]=dst;
                    dst=destination(body,b.partition/width);
                }
                auto& h=patches[a.lane];
                auto& m=manifolds[a.lane];
                if(a.side) m.outB=h.outB=dst;
                else m.outA=h.outA=dst;
            }
        }
    }

    std::vector<char> packSource(const std::vector<physx::vk::TgsManifold>* compact=nullptr) const
    {
        std::vector<char> bytes;
        auto append=[&](const auto& items)
        {
            if(items.empty()) return;
            const char* src=reinterpret_cast<const char*>(items.data());
            bytes.insert(bytes.end(),src,src+items.size()*sizeof(items[0]));
        };
        append(frames); append(compact ? *compact : manifolds); append(points); append(indices);
        bytes.resize((bytes.size()+15)&~size_t(15));
        return bytes;
    }
};

template<typename Visitor> bool visitPrep(Visitor&& visit,bool cudaReference)
{
    for(bool realtime:{false,true})
        for(bool reuse:{false,true})
            for(uint32_t n:{1u,16u,31u,32u,33u,65u})
                for(uint32_t slabs:{1u,3u})
                {
                    PrepCase c(n,slabs,slabs==1 ? 1 : 2,realtime,reuse);
                    if(!visit(c)) return false;
                }
    // Cross the 128*128 boundary of the hierarchical row-offset scan.
    {
        PrepCase c(16385,1,1,true,false);
        if(!visit(c)) return false;
    }
    // Holes in a body's partition bitmap, partial 32-partition groups and
    // constraints which change a body's side between consecutive batches.
    for(uint32_t width:{1u,2u,4u,8u,16u,32u})
    {
        PrepCase c(9,32/width+1,width,true,false);
        for(uint32_t i=0;i<c.manifolds.size();++i)
        {
            auto& m=c.manifolds[i];
            auto& h=c.patches[i];
            if(m.bodyA==0xffffffffu) continue;
            if(i%32>=(1+(i/32*5+8)%9))
            {
                h={}; m={};
                h.bodyA=m.bodyA=0xffffffffu;
                continue;
            }
            if((i/32)%3==2)
            {
                std::swap(m.bodyA,m.bodyB);
                std::swap(h.bodyA,h.bodyB);
                m.normalRestitution.y=-m.normalRestitution.y;
            }
        }
        c.buildLinks();
        if(!visit(c)) return false;
    }
    // Exercise the full PxU8 count range and a target velocity on point 254.
    for(uint32_t count:{32u,127u,255u})
    {
        PrepCase c(2,1,1,true,false);
        auto& m=c.manifolds[1];
        m.count=c.patches[1].normalCount=count;
        c.points.resize(m.firstPoint+count);
        c.rows.resize(m.firstRow+count+4);
        c.report.resize(c.points.size()+(c.patches.size()+3)*13,0);
        for(uint32_t j=0;j<count;++j)
        {
            float x=float(j)/512.f;
            c.points[m.firstPoint+j]={{x,0,0,-0.00390625f},{x,0,0,0.015625f}};
        }
        if(!visit(c)) return false;
    }
    // Contact geometry changes while routing is retained. Only the reference
    // driver receives a serialized previous patch. Vulkan reuses device memory.
    std::vector<physx::vk::TgsFrictionCache> previous;
    for(unsigned frame=1;frame<=12;++frame)
    {
        PrepCase c(33,1,1,true,false);
        c.historyStep=frame;
        c.previousCount=uint32_t(c.patches.size());
        c.cache.resize(2*c.previousCount);
        if(cudaReference && frame>1) std::copy(previous.begin(),previous.end(),c.cache.begin());
        for(uint32_t i=0;i<c.manifolds.size();++i)
        {
            auto& m=c.manifolds[i];
            if(m.bodyA==0xffffffffu) continue;
            m.firstPrevious=uint32_t(c.indices.size());
            m.previousCount=frame>1 ? 1 : 0;
            c.indices.push_back(i);
            c.frames[m.bodyA].position.y+=(frame==7 ? 0.0625f : 0.f);
            for(uint32_t j=0;j<m.count;++j)
                c.points[m.firstPoint+j].positionSeparation.x+=float(frame%4)/128;
            // Balance persistent resting contacts with sliding ones. Moving
            // one frame along the normal must invalidate a retained anchor.
            if(i%16==0)
            {
                c.points[m.firstPoint].positionSeparation.x=0;
                for(const auto id:{m.bodyA,m.bodyB})
                {
                    c.frames[id].linearMass.x=c.bodies[id].linear.x=0;
                    c.frames[id].angularClamp.y=c.bodies[id].angular.y=0;
                }
            }
        }
        if(!visit(c)) return false;
        if(cudaReference) previous.assign(c.cache.begin()+c.previousCount,c.cache.end());
    }
    return true;
}
} // namespace regression
