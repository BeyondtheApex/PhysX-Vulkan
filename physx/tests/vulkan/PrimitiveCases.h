// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../source/vulkan/PrimitiveData.h"
#include "TgsFrameCases.h"
#include <vector>

namespace regression {
namespace primitive {
using namespace physx::vk;
struct Case
{
    std::vector<PrimitivePair> pairs;
    std::vector<PrimitiveShape> shapes;
    std::vector<PrimitiveTransform> poses;
    std::vector<PrimitiveMaterial> materials;
    std::vector<PrimitiveContact> results;
    std::vector<PrimitiveInstance> instances;
    Case()=default;
    void platform(const FrameCase& c,bool local)
    {
        const auto n=c.previousCount;
        pairs.resize(n);
        results.resize(n);
        shapes={{0.5f,0,0,0,0,{}},{2,0.5f,160,3,0,{}}};
        if(c.mode==4) shapes={{0.25f,0.5f,0,2,0,{}},{0,0,0,1,0,{}}};
        materials={{0.375f,0.75f,0,0,0,0,0,0}};
        poses.resize(n+1);
        if(local) instances.resize(n+1);
        const auto& f=c.frames[c.mode==5 ? 0 : 1];
        poses[n]={f.rotation,f.position};
        poses[n].positionDistance.w=0.015625f;
        if(local) instances[n]={poses[n],0xffffffffu,{}};
        for(uint32_t i=0;i<n;++i)
        {
            const auto node=c.slots[c.manifolds[i].bodyA].node;
            pairs[i]={0,1,i,n};
            if(local)
                instances[i]={{{0,0,0,1},{0,0,0,0.015625f}},node,{}};
            else
            {
                poses[i]={c.sims[node].rotation,c.sims[node].position};
                poses[i].positionDistance.w=0.015625f;
            }
        }
    }
    explicit Case(uint32_t n) : pairs(n),shapes(n*2),poses(n*2),materials(19),results(n)
    {
        for(uint32_t i=0;i<materials.size();++i)
        {
            auto& m=materials[i];
            m={float(i%5)*0.125f,float(i%7)*0.125f,i%3 ? float(i%4)*0.25f : -float(i+1),
               i%3 ? 0.f : float(i)*0.5f,(i%6==0 ? 16u : 0u)|
               (i%7==1 ? 1u : 0u)|(i%5==2 ? 2u : 0u),i%4,i/3%4,i/4%4};
        }
        for(uint32_t i=0;i<n;++i)
        {
            const uint32_t kind=i%6,k=i/12;
            const uint32_t t0=kind<4 ? 0 : kind-3,t1=kind<4 ? kind : 2;
            const uint32_t a=2*i,b=a+1,x=2*(n-i-1),y=x+1;
            pairs[i]=i%12<6 ? PrimitivePair{a,b,x,y} : PrimitivePair{b,a,y,x};
            auto shape=[](uint32_t type,uint32_t m) {
                PrimitiveShape s={};
                s.type=type;
                s.material=m;
                s.x=type==0 ? 0.5f : 1.f;
                s.y=type==2 ? 0.25f : 1.f;
                s.z=1.f;
                return s;
            };
            shapes[a]=shape(t0,(i*7+k)%19);
            shapes[b]=shape(t1,(i*5+3+k)%19);
            if(kind==5 && k%4==1) shapes[a].x=0.5f;
            if(kind==5 && k%4==2) shapes[b].x=0.5f;
            if(k%20==11 && t1==2) shapes[b].x=0;
            // Unknown, previously separated and previously touching. Other
            // flags must survive. Transform indices run in reverse order.
            results[i].state=(0x20u+i%3)<<16;
            if(i%3==2) results[i].state|=1u<<8;
        }
        setPoses(0);
    }
    void setPoses(uint32_t step)
    {
        for(uint32_t i=0;i<pairs.size();++i)
        {
            const uint32_t k=i/12,kind=i%6,id=uint32_t(poses.size())-2*i-2;
            auto& a=poses[id];
            auto& b=poses[id+1];
            const float margin=k%5==0 ? 0.f : 0.03125f;
            a={{0,0,0,1},{0,0,0,margin}};
            b=a;
            const float r=kind==0 ? 1.f : kind==1 ? 0.5f : kind==2 ? 0.75f :
                          kind==3 ? 1.5f : kind==4 ? 0.25f : 0.5f;
            float d=r+2*margin;
            switch(k%10)
            {
            case 0: d=0; break;
            case 1: d=0.00005f; break;
            case 2: d=0.0002f; break;
            case 3: d-=0.125f; break;
            case 4: d+=0.125f; break;
            case 5: break; // exact boundary
            case 6: d=-0.25f; break;
            default: d-=float(k%23+1)/32; break;
            }
            if(step==2) d=4;
            if(step==3) d=0.125f;
            if(kind==2 || kind==5) a.positionDistance.y=d;
            else if(kind==4) b.positionDistance.x=d;
            else a.positionDistance.x=d;
            if(k%10>=7)
            {
                a.positionDistance.z=0.125f;
                a.positionDistance.y+=0.1875f;
                b.positionDistance.x+=0.0625f;
                if(k%10==7) b.rotation={0.5f,0.5f,0.5f,0.5f};
                if(k%10==8) b.rotation={0,0.6f,0,0.8f};
                if(k%10==9) a.rotation={0,0,0.6f,0.8f};
            }
            if(kind==3 && k%10==6) a.positionDistance={0.f,-0.75f,0.f,margin};
            if(kind==3 && k%10==7 && step!=2) a.positionDistance={1.125f,1.125f,1.125f,margin};
            if(kind==5 && k%10==6) b.rotation={0,1,0,0};
            if(kind==5 && k%10==3) b.positionDistance.x=0.625f;
        }
    }
    std::vector<char> pack() const
    {
        std::vector<char> bytes;
        auto append=[&](const auto& v) {
            const auto* src=reinterpret_cast<const char*>(v.data());
            bytes.insert(bytes.end(),src,src+v.size()*sizeof(v[0]));
        };
        append(pairs); append(shapes); append(materials);
        if(!instances.empty()) append(instances);
        return bytes;
    }
};
constexpr unsigned sizes[]={1,127,128,129,1543,16384,16385};
constexpr unsigned steps=4;

// Every frame reverses manager order. Manager zero moves outside the
// generation distance in frame one, but stays in the persistent manifold.
inline void planeCases(Case& c,unsigned step)
{
    const TgsVector orientations[]={{0,0,0,1},{0,0,0.6f,0.8f},{0,0.28f,0,0.96f},
                                    {0.36f,0.48f,0,0.8f},{0.5f,0.5f,-0.5f,0.5f}};
    for(uint32_t i=0;i<c.pairs.size();i++)
    {
        const uint32_t j=2*i,k=j+1;
        c.shapes[j]={0.5f,0.75f,1.f,3,(i+3)%19,{}};
        c.shapes[k]={0,0,0,1,i%19,{}};
        c.pairs[step%2 ? c.pairs.size()-1-i : i]={j,k,j,k};
        float x=i ? float(i%21)/16 : 0.5302734375f;
        if(step==1) x+=1.f/256;
        if(step==2) x+=1.f/16;
        if(step==3) x+=2;
        c.poses[j]={orientations[(i+(step==5 ? 1 : 0))%5],{x,float(i%7)/8,0,0.015625f}};
        c.poses[k]={{0,0,0,1},{0,0,0,0.015625f}};
    }
}
constexpr unsigned planeSteps=6,planeCount=259;

constexpr unsigned capsuleBoxSteps=6,capsuleBoxCount=518;
inline void capsuleBoxCases(Case& c,unsigned step)
{
    for(uint32_t i=0;i<c.pairs.size();++i)
    {
        const unsigned j=2*i,k=j+1,index=i%(capsuleBoxCount/2),kind=index%12;
        const float half=kind==2 ? 1.5f : kind==3 ? 0.75f : 0.5f;
        c.shapes[j]={half,0.25f,0.25f,2,(i+3)%19,{}};
        c.shapes[k]={1,0.5f,0.75f,3,i%19,{}};
        const unsigned slot=step%2 ? capsuleBoxCount-1-i : i;
        c.pairs[slot]=i/12%2 ? PrimitivePair{k,j,k,j} : PrimitivePair{j,k,j,k};
        const float d=float((index/24)%11)/64;
        float x=kind==3 ? 0.625f : 0.f,y=0.6875f+d,z=0;
        TgsVector q={0,0,0,1};
        if(kind==1) { q={0.5f,0.5f,0.5f,0.5f}; y+=half; }
        if(kind==4) { y=-y; z=0.25f; }
        if(kind==5) { z=0.875f; y=0.625f+d; }
        if(kind==6) { x=1.625f; y=0.625f+d; z=0.875f; }
        if(kind==7) { x=1.6875f+d; y=0; }
        if(kind==8) { q={0,0,0.6f,0.8f}; y+=0.48f; }
        if(kind==9) { q={0,0.28f,0,0.96f}; x=0.75f; }
        if(kind==10) { y=0.375f; z=d; }
        if(kind==11) { z=0.9375f+d; y=0; }
        if(step==1) x+=1.f/512;
        if(step==2) x+=1.f/16;
        if(step==3) y+=3;
        if(step==5) q={0,0.6f,0,0.8f};
        c.poses[j]={q,{x,y,z,0.015625f}};
        c.poses[k]={{0,0,0,1},{0,0,0,0.015625f}};
        if(i>=capsuleBoxCount/2)
        {
            // Repeat in a translated frame with cyclically permuted axes.
            const TgsVector rotated={0.5f*(q.w+q.x+q.z-q.y),0.5f*(q.w+q.y+q.x-q.z),
                                     0.5f*(q.w+q.z+q.y-q.x),0.5f*(q.w-q.x-q.y-q.z)};
            c.poses[j]={rotated,{z+2,x-2,y+1,0.015625f}};
            c.poses[k]={{0.5f,0.5f,0.5f,0.5f},{2,-2,1,0.015625f}};
        }
    }
}

// Encode the same hull through eCONVEXMESH instead of the box shortcut.
// Both GPU implementations receive the original shape and transform order.
inline void roundedHullCases(Case& c,unsigned step,bool sphere)
{
    capsuleBoxCases(c,step);
    for(uint32_t i=0;i<c.pairs.size();++i)
    {
        auto& hull=c.shapes[2*i+1];
        hull.type=5;
        if(!sphere) continue;
        auto& s=c.shapes[2*i];
        s.type=0;
        s.x=s.y;
        auto& pt=c.poses[2*i].positionDistance;
        const unsigned j=i%(capsuleBoxCount/2),kind=j%12;
        // Move the end-on and corner samples to the sphere surface.
        const bool rotated=i>=capsuleBoxCount/2;
        if(kind==1 || kind==8) (rotated ? pt.z : pt.y)-=kind==1 ? 0.5f : 0.48f;
        if(kind==6 || kind==7) (rotated ? pt.y : pt.x)-=0.5f;
    }
}

// Face containment, crossed faces, tilted edges and vertex contacts.
// Reverse the manager table each frame without changing shape ownership.
constexpr unsigned polyCount=capsuleBoxCount+64;
inline void polyCases(Case& c,unsigned step,bool twoMeshes)
{
    for(unsigned i=0;i<c.pairs.size();++i)
    {
        unsigned j=i*2,k=j+1,kind=i<capsuleBoxCount ? i%10 : 10;
        c.shapes[j]={0.5f,0.25f,kind==2 ? 1.f : 0.375f,twoMeshes ? 5u : 3u,(i+3)%19,{}};
        c.shapes[k]={1,0.5f,0.75f,5,i%19,{}};
        unsigned slot=step%2 ? polyCount-1-i : i;
        c.pairs[slot]=i/10%2 ? PrimitivePair{k,j,k,j} : PrimitivePair{j,k,j,k};
        float d=float(int(i/20%12)-7)/64.f;
        float x=0,y=0.75f+d,z=0;
        TgsVector q={0,0,0,1};
        if(kind==1) x=0.875f;
        if(kind==3) { x=-0.8125f; z=0.625f; }
        if(kind==4) { q={0,0.28f,0,0.96f}; z=-0.5625f; }
        if(kind==5) { q={0,0,0.6f,0.8f}; y=1.05f+d; }
        if(kind==6) { q={0.36f,0.48f,0,0.8f}; y=1.1f+d; }
        if(kind==7) { y=0; x=-1.5f-d; }
        if(kind==8) { y=0.375f; z=1.125f+d; }
        if(kind==9) { x=1.4375f; z=1.0625f; y=-y; }
        if(kind==10)
        {
            // A's local X edge at (-halfY,+halfZ) passes through
            // B's top-front X edge. The common normal is (0,20,9)
            // normalized, distinct from all twelve face normals.
            q={0.36f,0.48f,0,0.8f};
            float shift=float(int((i-capsuleBoxCount)%16)-9)/256.f;
            x=-0.2016f;
            y=0.9012f+shift;
            z=0.789f+0.45f*shift;
        }
        if(step==1) x+=1.f/512;
        if(step==2) x+=1.f/16;
        if(step==3) y+=4;
        if(step==5) q={0.5f,0.5f,0.5f,0.5f};
        c.poses[j]={q,{x,y,z,0.015625f}};
        c.poses[k]={{0,0,0,1},{0,0,0,0.015625f}};
    }
}

// Clipped faces of differing aspect ratios, skew edges, exact ties,
// overlapping and separated boxes. Vary both orientations and pair order.
inline Case boxCases()
{
    const uint32_t n=4099;
    Case c(n);
    const TgsVector rotations[]={{0,0,0,1},{0,0.6f,0,0.8f},{0,0,0.28f,0.96f},
        {0.5f,-0.5f,0.5f,0.5f},{0.36f,0.48f,0,0.8f},{0.48f,0,-0.64f,0.6f}};
    for(uint32_t i=0;i<n;++i)
    {
        const uint32_t j=i*2,k=j+1;
        c.shapes[j]={1,0.5f,i%3 ? 1.f : 0.25f,3,c.shapes[j].material,{}};
        c.shapes[k]={i%5 ? 0.75f : 1.f,0.5f,1,3,c.shapes[k].material,{}};
        c.poses[j]={rotations[i/6%6],{0,0,0,0.015625f}};
        c.poses[k]={rotations[i%6],{float(int(i*31%47)-23)/16,
            i%11 ? float(i%27+8)/16 : 1.f,float(int(i*17%53)-26)/16,0.015625f}};
        if(i<6) c.poses[k].positionDistance={0,1,0,0.015625f};
    }
    return c;
}

// Explicit expected identities, independent of the Vulkan manager table.
// Old slots 127 and 128 fill holes 1 and 4. The pending tail is changed
// by a swap removal and a refresh. Step 3 empties the whole bucket.
constexpr unsigned capacity=133;
inline std::vector<unsigned> managerOrder(unsigned step)
{
    std::vector<unsigned> ids;
    const unsigned keep=step==0 ? 132 : step==3 ? 0 : step==4 ? 129 : 126;
    for(unsigned i=0;i<keep;++i) ids.push_back(i);
    if(step==1 || step==2)
    {
        ids[1]=127;
        ids[4]=128;
        ids.push_back(4);
        if(step==1) ids.insert(ids.end(),{1,130,129});
    }
    return ids;
}
inline Case managerCase(unsigned step,const std::vector<unsigned>& ids)
{
    Case c(capacity);
    c.setPoses(step%4);
    const auto all=c.pairs;
    c.pairs.resize(ids.size());
    c.results.resize(ids.size());
    for(unsigned i=0;i<ids.size();++i) c.pairs[i]=all[ids[i]];
    return c;
}
}
}
