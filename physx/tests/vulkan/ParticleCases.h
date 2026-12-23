// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <vector>
#include <cstdint>
#include <cstring>

namespace particleFixture
{
using U=uint32_t;
constexpr char version[]="PhysX-4f5f4773/Particles/11";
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
    U limit() const { return n==8193?96:n==4095?33:n==65539?8:48; }
    U restBase() const { return 1+n+groups+materials*stride; }
    bool hasRest() const { return mode>0 && mode<4; }
    bool potentials() const { return (mode&1)!=0; }
    bool enableDiffuse() const { return n!=129; }
    bool disabled() const { return n==128 && mode==1; }
    float radius() const { return n==4095?.31f:cell; }
    float restOffset() const { return .31f*radius(); }
    float restDensity() const { return 2.3f; }
    float surfaceScale() const { return 3.1f; }
    float lambda() const { return .078125f; }
    float spiky1() const { return 15.f/(3.14159265f*radius()*radius()*radius()); }
    float spiky2() const { return 30.f/(3.14159265f*radius()*radius()*radius()*radius()); }
    float boundary() const { return (mode&2)?.375f:0.f; }
    U steps() const { return (mode&1)?4:0; }
    U locks() const { return (mode+(n==4095 || n==31?4u:0u))&7u; }
    float maxVelocity() const { return n==8193?.015f:n==4095?.24f:10.25f; }
    float mixing() const { return n==4095?.4f:.75f; }
    float epsilon() const { return mode==0?0.f:n==8193?1.e-8f:.00001f; }
    std::vector<U> corrections() const
    {
        std::vector<U> v(4+4*n+4,0x5a5a5a5a);
        v[0]=v[1]=0;
        for(U i=0;i<n;++i)
        {
            v[4+4*i]=word(float(int(i%5)-2)*.375f);
            v[5+4*i]=word(float(int(i%3)-1)*.0625f);
            v[6+4*i]=word(float(int(i%7)-3)*.125f);
            v[7+4*i]=word(float(i%5));
        }
        return v;
    }
    U iterations() const { return diffuse()?0:n==8193?6:n==4095?5:n==128?4:0; }
    bool skipPosition() const { return mode==3; }
    float step() const { return (mode&1)?dt*.25f:dt; }
    float coefficient() const { return (mode&2)?.8125f:1.f; }
    float relaxation() const { return (mode&1)?.76f:1.125f; }
    U workspace() const
    {
        const U a=4+8*groups+15*n,b=4+4*groups+16*n+2*n*limit();
        return a>b?a:b;
    }
    float dt,cell;
    V gravity;
    std::vector<V> state;
    std::vector<U> meta,aux;
    std::vector<U> sorted,neighbors,fluid,solved,updated;
    bool diffuse() const { return mode>=4; }
    Case(U size,U flags) : n(size),live(flags==6?0:flags==5?n*2/3:n),mode(flags),
        dt(n%2?1.f/60.f:1.f/128.f),cell(n%2?.375f:.125f),gravity{.172f,-9.81f,1.37f,0},
        state(4*n+1,V{9,8,7,6}),meta(restBase()+(hasRest()?4*n:0)),aux(4+(flags>=4?3:27)*n+1,0xbaadf00d),
        sorted(20*n+2*cells()+4,0xffffffff),neighbors(diffuse()?4:n*(3*limit()+1)+4,0xabcdef01)
    {
        fluid.resize(diffuse()?4:workspace()+4,0xbaadf00du);
        if(!diffuse()) solved.resize(8*n+2*n*limit());
        if(iterations()) updated.resize(20*n+2*n*limit());
        fluid[0]=fluid[1]=fluid[2]=0;
        if(!diffuse()) for(U i=0;i<n;++i)
            fluid[4+4*groups+7*n+i]=word(.03125f*float(i%11));
        meta[0]=live;
        aux[0]=0;
        for(U i=0;i<groups;++i) meta[1+n+i]=(i*7+1)%materials;
        for(U i=0;i<materials;++i)
        {
            U* material=meta.data()+1+n+groups+stride*i;
            material[0]=word(.24f*float(i));
            material[2]=word(.28f*float(i));
            material[4]=word(1.75f);
            material[6]=word(.073f*float(i));
            material[12]=word(.004f*float(i+1));
            material[13]=word(.89f);
            material[14]=word(.94f);
            material[1]=word(i==4?256.f:.176f*float(i));
            material[7]=word(i==4?0.f:.024f*float(i+1));
            material[8]=word(i%2?.64f:0.f);
            material[9]=word(.03f*float(i));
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
            if(!diffuse() && (n==8193 || n==4095))
            {
                meta[1+i]=(i%3)|((i%8)<<20);
                float scale=n==8193?.001f:.021f;
                for(V* v:{&state[i],&state[n+i]})
                {
                    v->x*=scale; v->y*=scale; v->z*=scale;
                }
            }
            if(!hasRest()) meta[1+i]&=~0x200000u;
            if(hasRest())
            {
                V rest={float(i%11)*.03125f,float(i%3)*.04f,0,1};
                std::memcpy(meta.data()+restBase()+4*i,&rest,16);
            }
        }
    }
};
}
