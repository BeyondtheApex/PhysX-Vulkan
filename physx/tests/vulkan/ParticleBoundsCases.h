// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleCases.h"

namespace particleFixture
{
struct BoundSize { U count,diffuse,active; };
constexpr BoundSize boundSizes[]={
    {1,0,0},{31,7,7},{127,129,128},{128,1024,0},{129,1025,1025},
    {1024,0,0},{1025,37,5},{65539,65540,65538},{1050625,1029,513}
};
struct BoundCase
{
    BoundSize size;
    U tiles;
    float distance;
    std::vector<V> main,diffuse;
    explicit BoundCase(BoundSize s) : size(s),
        tiles(((s.count>s.diffuse?s.count:s.diffuse)+1023)/1024),
        distance(s.count==1?0.f:.03125f),main(3*s.count),diffuse(3*s.diffuse+1)
    {
        U seed=0x12a8c5;
        auto random=[&](){ seed=1664525u*seed+1013904223u; return (int(seed>>10)-2097152)/65536.f; };
        auto fill=[&](std::vector<V>& data,U capacity,U live,bool secondary){
            for(U i=0;i<capacity;++i)
            {
                V origin={random(),random(),random(),float(i%3)};
                V predicted={origin.x+random(),origin.y+random(),origin.z+random(),origin.w};
                if(secondary && i+1==live) predicted.z=200.f;
                if(!secondary && i+1==live) predicted.x=-135.f;
                if(i>=live) predicted={-1.e8f,1.e8f,-1.e8f,1.f};
                data[i]=predicted;
                data[2*capacity+i]=origin;
            }
        };
        fill(main,s.count,s.count,false);
        fill(diffuse,s.diffuse,s.active,true);
    }
};
}
