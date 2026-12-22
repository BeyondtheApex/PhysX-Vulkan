// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <vector>

namespace regression {
struct Vec { float x,y,z,w; };
struct Parameters
{
    uint32_t bodies, start, articulations, slabs, averageBase, outputBase, lanes;
};

struct Case
{
    Parameters p;
    std::vector<Vec> velocities;
    std::vector<uint32_t> refs, active;

    Case(uint32_t n, uint32_t slabs)
    {
        p={n,3,2,slabs,192,192+96*((n*slabs+31)/32),1};
        while(p.lanes<slabs && p.lanes<32) p.lanes*=2;
        const uint32_t total=n+p.start+p.articulations;
        velocities.resize(p.outputBase+3*total);
        refs.resize(n*slabs,0xffffffffu);
        active.resize(total*((slabs+31)/32),0);
        unsigned seed=n*1951+slabs;
        auto sample=[&]() {
            seed=1664525u*seed+1013904223u;
            return float(int(seed>>20)-2048)/64.0f;
        };
        for(auto& v:velocities) v={sample(),sample(),sample(),sample()};
        for(uint32_t i=0;i<n;++i)
        {
            if(i%7==0) continue; // no valid reference: velocity and masks must be left unchanged
            for(uint32_t s=0;s<slabs;++s)
            {
                if(i%3 && (i+s)%4==0) continue;
                refs[i*slabs+s]=i;
                active[i+p.start+(s/32)*total] |= 1u<<(s%32);
            }
        }
    }
};

constexpr uint32_t sizes[]={1,2,3,7,17,31,32,33,129};
constexpr uint32_t partitions[]={1,2,3,4,5,8,13,16,23,31,32,33,63,64,65};
} // namespace regression
