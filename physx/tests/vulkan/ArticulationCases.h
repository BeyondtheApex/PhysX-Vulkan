// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../source/vulkan/ArticulationData.h"
#include <vector>
#include <cmath>

namespace regression { namespace articulation {
using namespace physx::vk::articulation;
using physx::vk::articulation::Vec;
constexpr unsigned batchCount=16;
constexpr unsigned frameCount=8;
struct FrameSample
{
    Vec position,rotation;
    Spatial velocity,solverDelta,constraintForces,externalChain;
};
static_assert(sizeof(FrameSample)==160,"Frame sample ABI");
struct Batch
{
    std::vector<Tree> trees;
    std::vector<Link> links;
    std::vector<Dof> dofs;
    std::vector<Frame> frames;
    std::vector<Control> controls;
    float stepDt;
    bool tgs,guarded,integrate,finalize;
    unsigned velocityReads;
    std::vector<Iteration> iterations;
    std::vector<SelfImpulse> requests;
    std::vector<uint32_t> offsets;
    uint32_t maxPath=0,pathCells=0;
    Vec gravityDt;
    bool disableSleep=false,secondBank=false;
    std::vector<TreeSleep> sleep;
    std::vector<PublishedLink> initial;
    bool substeps,local;
    explicit Batch(uint32_t mode) : gravityDt{0.75f,-9.81f,-1.25f,mode<2?1.f/60.f:1.f/120.f},substeps((mode&1)!=0),local(mode>=4)
    {
        tgs=mode%2!=0;
        finalize=mode>=10;
        integrate=mode==11 || mode==13 || mode==15;
        velocityReads=mode>=10?3:2;
        guarded=mode==8 || mode==9;
        if(mode>=12 && mode!=15) substeps=false;
        stepDt=gravityDt.w/(tgs?4.f:1.f);
        for(uint32_t it=0;it<6;++it)
        {
            const bool split=mode==4 || mode==5 || mode==12 || mode==13;
            Iteration iter={tgs?stepDt*float(it<4?it:4):0.f,tgs?.7f:.8f,split?BeforeContacts:Combined,it>=4};
            iterations.push_back(iter);
            if(split) { iter.order=AfterContacts; iterations.push_back(iter); }
        }
        uint32_t seed=7903;
        auto number=[&](){ seed=1664525u*seed+1013904223u; return float(int(seed>>16)-32768)/32768.f; };
        auto vector=[&](float scale)->Vec { return {number()*scale,number()*scale,number()*scale,0}; };
        const uint32_t counts[]={1,2,3,7,31,32,33,64,127,128,129,255};
        for(uint32_t a=0;a<(mode==14?2049u:mode>=8?12u:mode%4<2?67u:3u);++a)
        {
            Tree t={uint32_t(links.size()),mode==14?8u:mode>=8?(a<5?2u:counts[a]):mode%4<2?counts[a%12]:a+1,uint32_t(dofs.size()),0};
            for(uint32_t i=0;i<t.count;++i)
            {
                const uint32_t k=uint32_t(links.size());
                Link b={};
                b.tree=a;
                b.parent=i==0?k:(a%3==0?k-1:(a%3==1?t.first:t.first+(i-1)/2));
                b.dof=uint32_t(dofs.size());
                b.dofs=i && mode%4<2?k%4:0;
                if(mode>=8 && i)
                {
                    b.jointType=a<5?a:1+(k%4);
                    b.dofs=b.jointType==4?3u:b.jointType==0?0u:1u;
                }
                b.flags=(k%3?0:DisableGravity)|(a%4?HasAcceleration:0)|(k%2?RetainAcceleration:0);
                b.fixedBase=!i && a%3==1;
                if(mode<8) b.jointType=b.dofs==0?0:b.dofs==1?1+(k/4)%4:4;
                b.cfmScale=k%5==0?0.f:k%5==1?1.f:float(1+k%21)*.013f;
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
                if(mode>=8)
                {
                    if(a<5)
                    {
                        // Singular scalar, spherical and root blocks, in a known frame.
                        b.rotation={0,0,0,1};
                        b.position={float(i),0,0,0};
                        b.inverseInertiaMass={0,1,2,i && a==1?0.f:1.f};
                    }
                    if(b.fixedBase) b.angular=b.linear={};
                }
                if(mode>=10)
                {
                    // Rest configuration: anchors coincide in world space and the
                    // child COM is displaced along +X from the joint origin.
                    b.rotation={0,0,0,1};
                    b.position=i?links[b.parent].position:Vec{};
                    if(i) b.position.x+=.25f;
                    b.inverseInertiaMass={3,4,5,1};
                    b.angular=b.linear={};
                    b.externalLinear=vector(.35f);
                    b.externalAngular=vector(.5f);
                    b.cfmScale=.025f;
                    if(mode==15)
                    {
                        // A common cyclic permutation takes local X to world Y.
                        // Adjacent links differ by a half turn around local X.
                        b.position=i?links[b.parent].position:Vec{};
                        if(i) b.position.y+=.25f;
                        Vec q=i?links[b.parent].rotation:Vec{};
                        b.rotation=i?Vec{q.w,q.z,-q.y,-q.x}:Vec{.5f,.5f,.5f,.5f};
                        if(!i && !b.fixedBase)
                        {
                            b.angular={.15f,-.25f,.4f,0};
                            b.linear={.75f,-.125f,.5f,0};
                        }
                    }
                }
                for(uint32_t j=0;j<b.dofs;++j)
                {
                    Dof d={vector(1),vector(2),{}};
                    d.armatureEffort={k%7?.125f*float(1+j):0.f,float(int(k%13)-6)+.25f*float(j),.375f,0};
                    d.angularSpeed.w=number()*5;
                    if(local)
                    {
                        d.linear.w=a%5==0?10.f:a%5==1?0.f:1.25f+.5f*number();
                        if(k%11==0) d.angularSpeed.w=0;
                    }
                    if(mode>=8)
                    {
                        const float speed=d.angularSpeed.w,limit=d.linear.w;
                        d.angularSpeed={0,0,0,speed};
                        d.linear={0,0,0,limit};
                        if(b.jointType==1) d.linear.x=1.f;
                        else
                        {
                            d.angularSpeed.x=j==0?1.f:0.f;
                            d.angularSpeed.y=j==1?1.f:0.f;
                            d.angularSpeed.z=j==2?1.f:0.f;
                            if(a>=5)
                            {
                                // Angular column crossed with the offset to the body COM.
                                d.linear.x=.25f*d.angularSpeed.y+.5f*d.angularSpeed.z;
                                d.linear.y=.125f*d.angularSpeed.z-.25f*d.angularSpeed.x;
                                d.linear.z=-.5f*d.angularSpeed.x-.125f*d.angularSpeed.y;
                            }
                        }
                        if(a<5) d.armatureEffort.x=0;
                    }
                    if(mode>=10)
                    {
                        d.angularSpeed.w*=.125f;
                        d.linear={0,0,0,.65f+float(k%3)};
                        if(b.jointType==1) d.linear.x=1;
                        else
                        {
                            d.linear.y=d.angularSpeed.z*.125f;
                            d.linear.z=-d.angularSpeed.y*.125f;
                        }
                        d.armatureEffort={.05f,.025f,.025f,0};
                        if(mode==15 && (b.jointType==2 || b.jointType==3))
                            d.angularSpeed.w=k%8<4?.5f:-.5f;
                    }
                    dofs.push_back(d);
                }
                t.dofs+=b.dofs;
                links.push_back(b);
            }
            trees.push_back(t);
        }
        for(const auto t:trees)
        {
            offsets.push_back(uint32_t(requests.size()));
            auto emit=[&](uint32_t i,uint32_t j)
            {
                uint32_t steps=0;
                for(uint32_t u=i,v=j;u!=v;++steps)
                    if(u>v) u=links[u].parent;
                    else v=links[v].parent;
                if(steps>maxPath) maxPath=steps;
                requests.push_back({i,j,pathCells,steps,{vector(3),vector(1)},{vector(2),vector(4)}});
                pathCells+=steps;
            };
            for(uint32_t i=t.first+1;i<t.first+t.count;++i)
            {
                emit(links[i].parent,i);
                emit(i,links[i].parent);
                if(i%7==0) emit(i,i);
            }
            if(t.count>2)
            {
                uint32_t last=t.first+t.count-1;
                emit(t.first,last);
                emit(t.first+1,last);
                emit(last,last-t.count/2);
            }
        }
        for(const auto& l:links)
        {
            uint32_t i=uint32_t(frames.size());
            const Vec id={0,0,0,1};
            frames.push_back({vector(.5f),i%3?id:links[l.parent].rotation,
                              vector(.35f),i%5?id:l.rotation,{}});
            if(mode>=10) frames.back()={{.125f,0,0,0},id,{-.125f,0,0,0},id,{}};
            // Cycle joint-frame XYZ to YZX on single-axis links. Local Z
            // now points along the same body X motion column as before.
            const bool cycle=(mode==12 || mode==13) && l.dofs==1;
            if(cycle) frames.back().parentQ=frames.back().childQ={.5f,.5f,.5f,.5f};
            if(mode==15 && l.parent!=i) frames.back().parentQ={1,0,0,0};
            for(uint32_t k=0;k<l.dofs;++k)
            {
                uint32_t j=l.dof+k;
                Control c={};
                c.axis=l.jointType==1?3+i%3:(i+k)%3;
                c.motion=j%2+1;
                c.driveType=j%5==0?2:j%2;
                c.limitsAreForces=l.tree%2;
                c.state={number()*3,i%7?number()*2:0,number()*4,.05f*float(i%6)};
                if(c.driveType!=2)
                    c.gains={j%7?300.f:0.f,j%3?12.f:0.f,j%11?15.f:0.f,j%4?0.f:13.f};
                c.limits={-.6f,.75f,j%3?.03f:0.f,j%5?.125f:0.f};
                c.friction={j%3==0?.8f:0.f,j%3==0?.65f:0.f,j%4?.025f:0.f,3.f+float(j%9)};
                if(mode>=10)
                {
                    c.axis=(l.jointType==1?3:k)+(cycle?2u:0u);
                    c.state.x=0;
                    c.state.y*=.1f;
                    c.state.z*=.2f;
                    c.limits.x=-.01f;
                    c.limits.y=.01f;
                    if(mode==15 && (l.jointType==2 || l.jointType==3))
                    {
                        c.motion=2;
                        c.driveType=2;
                        c.state.x=i%8<4?6.28318530718f:-6.28318530718f;
                    }
                }
                controls.push_back(c);
            }
        }
        if(finalize)
        {
            disableSleep=mode==12 || mode==13;
            secondBank=mode==11 || mode==12 || mode==14;
            initial.resize(links.size());
            for(uint32_t a=0;a<trees.size();++a)
            {
                const auto t=trees[a];
                const float threshold=a%5==0?0.f:a%5==1?1.e4f:a%5==2?.02f:a%5==3?.2f:1.f;
                const float old=a%3==0?0.f:.25f;
                sleep.push_back({threshold,old,0x18u|(a%8)|0x40u,0});
                for(uint32_t i=t.first;i<t.first+t.count;++i)
                {
                    auto& v=initial[i];
                    const auto& l=links[i];
                    v.position=l.position;
                    v.rotation=l.rotation;
                    v.angularClamp=l.angular;
                    v.angularClamp.w=-.25f*float(1+i%9);
                    v.linearInvMass=l.linear;
                    v.linearInvMass.w=l.inverseInertiaMass.w;
                    const float counter=a%5==1?gravityDt.w*.5f:i%4==0?0.f:i%4==1?.06f:i%4==2?.2f:.4f;
                    v.sleepLinearWake={.0625f,-.09375f,.125f,counter};
                    v.sleepAngular={-.125f,.03125f,.0625f,0.f};
                }
            }
        }
        if(tgs && mode<10)
            for(auto& frame:frames) frame.deltaMotion={vector(.016f),vector(.012f)};
    }
};
// Consecutive partitions first reuse a distal link, then reach a
// sibling, an ancestor and the root. One cohort skips a partition.
// The pending slab survives the gap until this tree is read again.
struct PartitionCases
{
    static constexpr uint32_t rounds=5;
    std::vector<ImpulseRange> spans;
    std::vector<ImpulseSlab> slots[rounds];
    uint32_t width=0;
    static bool gap(uint32_t a,uint32_t r) { return a%5==2 && r==1; }
    explicit PartitionCases(const Batch& b)
    {
        for(uint32_t a=0;a<b.trees.size();++a)
        {
            const uint32_t n=b.trees[a].count,count=a==1?37:1+a%4;
            if(count>width) width=count;
            spans.push_back({uint32_t(slots[0].size()),count,count,0});
            for(uint32_t s=0;s<count;++s)
            {
                auto ids=[=](uint32_t r)
                {
                    ImpulseSlab v={};
                    v.link0=v.link1=UINT32_MAX;
                    if(r>=rounds || gap(a,r)) return v;
                    v.link0=r==3?n/2:r==4?0:n-1;
                    if(n>1 && s%3==0)
                    {
                        if(r==2 && !gap(a,1)) v.link1=n-2;
                        if(r==4) v.link1=n-1;
                    }
                    if(s%3==1) { v.link1=v.link0; v.link0=UINT32_MAX; }
                    return v;
                };
                for(uint32_t r=0;r<rounds;++r)
                {
                    ImpulseSlab slot=ids(r);
                    const auto next=ids(r+1);
                    slot.next0=next.link0;
                    slot.next1=next.link1;
                    const float f=float(1+(7*a+11*s+5*r)%23)/8192.f;
                    if(slot.link0!=UINT32_MAX) slot.z0={{f,-.25f*f,.5f*f,0},{-f,.75f*f,1.5f*f,0}};
                    if(slot.link1!=UINT32_MAX) slot.z1={{-.5f*f,f,-f,0},{.875f*f,-f,.5f*f,0}};
                    slots[r].push_back(slot);
                }
            }
        }
    }
};
// Sparse solver output. Several slabs may target the same link, with
// both endpoints in a single slab counting as a single reference.
struct SlabCases
{
    static constexpr unsigned rounds=3;
    std::vector<ImpulseRange> spans;
    std::vector<ImpulseSlab> slots;
    uint32_t width=0;
    SlabCases(const Batch& b,unsigned round)
    {
        auto impulse=[](uint32_t i)->Spatial
        {
            const float f=float(i%13+1)/4096.f;
            return {{f,-f*.75f,f*1.25f,0},{-f*1.5f,f*.375f,-f,0}};
        };
        for(uint32_t a=0;a<b.trees.size();++a)
        {
            const uint32_t n=b.trees[a].count;
            const uint32_t count=round==2?1u:a%11==0?0u:a%11==1?37u:1+(a*7+round)%9;
            spans.push_back({uint32_t(slots.size()),count,round==1?count:0u,0});
            if(count>width) width=count;
            for(uint32_t k=0;k<count;++k)
            {
                ImpulseSlab slot={};
                slot.link0=slot.link1=UINT32_MAX;
                if(round==2 || (k%7!=4 && a%13!=6))
                {
                    const uint32_t link=round==2?0:k%3==0?n-1:(7*k+a)%n;
                    if(k%4!=2) { slot.link0=link; slot.z0=impulse(31*a+k+round); }
                    if(k%4==2 || (n>1 && k%4==0))
                    {
                        slot.link1=k%4==2?link:(link+n/2)%n;
                        slot.z1=impulse(43*a+3*k+round);
                    }
                }
                slots.push_back(slot);
            }
        }
    }
};
} }
