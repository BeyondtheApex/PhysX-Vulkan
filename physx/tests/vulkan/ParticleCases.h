// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <vector>
#include <cstdint>
#include <cstring>

namespace particleFixture
{
using U=uint32_t;
constexpr char version[]="PhysX-4f5f4773/Particles/3";
constexpr U groups=17,materials=5,stride=15;
constexpr U sizes[]={1,31,128,129,1025,65539,8193,4095};
struct V { float x,y,z,w; };
inline U word(float f) { U u; std::memcpy(&u,&f,4); return u; }
struct Case
{
    U n,live,mode;
    U x() const { return n==8193?1:n==4095?8:32; }
    U y() const { return n==8193?1:n==4095?8:64; }
    U z() const { return n==8193?1:n==4095?8:128; }
    U cells() const { return x()*y()*z(); }
    float dt,cell;
    V gravity;
    std::vector<V> state;
    std::vector<U> meta,aux;
    std::vector<U> sorted;
    bool diffuse() const { return mode>=4; }
    Case(U size,U flags) : n(size),live(flags==6?0:flags==5?n*2/3:n),mode(flags),
        dt(n%2?1.f/60.f:1.f/128.f),cell(n%2?.375f:.125f),gravity{.172f,-9.81f,1.37f,0},
        state(4*n+1,V{9,8,7,6}),meta(1+n+groups+materials*stride),aux(4+(flags>=4?3:27)*n+1,0xbaadf00d),
        sorted(20*n+2*cells()+4,0xffffffff)
    {
        meta[0]=live;
        aux[0]=0;
        for(U i=0;i<groups;++i) meta[1+n+i]=(i*7+1)%materials;
        for(U i=0;i<materials;++i)
        {
            U* material=meta.data()+1+n+groups+stride*i;
            material[1]=word(i==4?256.f:.176f*float(i));
            material[3]=word(.67f*(float(i)-1.f));
        }
        U seed=0x12345678;
        auto sample=[&]() { seed=1664525u*seed+1013904223u; return float(int(seed>>12)-524288)/32768.f; };
        for(U i=0;i<n;++i)
        {
            meta[1+i]=(i%groups)|((i%8)<<20);
            state[i]={sample(),sample(),sample(),diffuse()?float(i%19)*.001f:i%7?.5f:0.f};
            if(i%13==0) state[i].x=float(int(i%97)-67)*cell;
            state[n+i]={sample(),sample(),sample(),-2};
        }
    }
};
}
