// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>
#include <cstdint>

namespace volumeTexture {
constexpr unsigned count=65536, batches=17;
struct Sample
{
    float value[8];
    unsigned x,y,z;
};
static_assert(sizeof(Sample)==44,"Texture probe layout");

inline void generate(Sample* samples,unsigned batch)
{
    uint32_t seed=batch?1111*batch:617;
    auto next=[&]() { seed=1664525u*seed+1013904223u; return seed>>8; };
    for(unsigned i=0;i<count;i++)
    {
        Sample& s=samples[i];
        s={};
        if(!batch && i<16384)
        {
            // Sweep the transition between adjacent results around a
            // zero crossing from a sparse floating-point distance field.
            s.x=s.y=18;
            s.z=254;
            s.value[0]=-0x1p-25f;
            s.value[4]=-0x1p-24f;
            s.value[1]=s.value[3]=s.value[5]=s.value[7]=0x1p-4f;
            s.value[6]=i?-float(i)*0x1p-37f:-6.664001972467304e-08f;
            continue;
        }
        s.x=next()%256;
        s.y=next()%256;
        s.z=next()%256;
        const unsigned range=batch?(i<16384?6:i<32768?13:i<49152?25:40):(i<32768?4:i<49152?20:36);
        for(float& v:s.value)
        {
            const int exponent=int(next()%range);
            const float significand=1.f+float(next()&0x7fffffu)*0x1p-23f;
            v=std::ldexp(significand,-exponent)*((next()&1)?-1.f:1.f);
        }
    }
}
}
