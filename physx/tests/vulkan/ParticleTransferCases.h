// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleCases.h"

namespace particleFixture
{
struct Transfers
{
    static constexpr U counts[]={0,1,31,33,513,0,127,129,7,11,3};
    static constexpr U masks[]={7,1,2,4,8,0,5,3,0,7,15};
    static constexpr U num=sizeof(counts)/sizeof(U),capacity=923;
    static constexpr U restBase=1+capacity+groups+materials*stride;
    static constexpr U maxCount(U i) { return counts[i]+i+1; }
    static constexpr U restStart(U i) { return (9*maxCount(i)+3)&~3u; }
    static constexpr bool rest(U i) { return i==4 || i==8; }
    std::vector<U> state,meta,user;
    U offset[num]={},start[num]={},live=0;
    Transfers()
    {
        U size=0;
        for(U i=0;i<num;++i)
        {
            start[i]=size;
            size+=(13*maxCount(i)+6)&~3u;
            offset[i]=live;
            live+=counts[i];
        }
        user.resize(size);
        state.resize(8*capacity);
        meta.resize(restBase+4*capacity);
        // Include arbitrary float payloads. Transport must be bit-exact.
        U bits=0;
        for(auto* v:{&user,&state,&meta})
            for(auto& word:*v) word=(++bits)*2654435761u;
        meta[0]=live;
    }
};
}
