// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumePairs.h"

namespace physx { namespace vk {

struct VolumePointFind
{
    PxU32 n,m,tets,nodes,edges,first,count,row;
    PxU32 stage,header,capacity,contacts,positions,friction,masks;
    float distance,thickness;
    PxU32 masksBase,maskCount;
};

// Repack the SDK collision-to-simulation remap with material friction.
// The caller retains this model until the frame completes.
bool packVolumePoint(Context&,Buffer&,const VolumePairs::Body&);

} }
