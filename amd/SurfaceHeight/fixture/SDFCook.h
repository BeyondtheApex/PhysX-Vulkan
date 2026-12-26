// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cooking/PxCooking.h"

namespace scenesdf {
using namespace physx;
inline PxTriangleMesh* cook(unsigned mode,bool skew,PxInsertionCallback& insertion,bool field=true)
{
    // Closed outward oriented rectangular mesh, with non-cubic grid.
    PxVec3 v[8];
    for(unsigned i=0;i<8;++i)
        v[i]=PxVec3(i&1 ? 1.f : -1.f,i&2 ? 0.75f : -0.75f,i&4 ? 0.5f : -0.5f);
    if(skew) for(auto& pt:v)
    {
        pt.x+=0.23f*pt.y-0.125f*pt.z+0.097f;
        pt.y+=0.16f*pt.z-0.043f;
        pt.z+=0.133f;
    }
    const unsigned faces[]={0,2,3,0,3,1,4,5,7,4,7,6,0,1,5,0,5,4,
                            2,6,7,2,7,3,0,4,6,0,6,2,1,3,7,1,7,5};
    PxSDFDesc sdf;
    sdf.spacing=skew ? 0.073f : 1.f/16;
    sdf.subgridSize=mode ? (skew ? 5u : 4u) : 0;
    sdf.bitsPerSubgridPixel=mode==1 ? PxSdfBitsPerSubgridPixel::e8_BIT_PER_PIXEL :
        mode==2 ? PxSdfBitsPerSubgridPixel::e16_BIT_PER_PIXEL : PxSdfBitsPerSubgridPixel::e32_BIT_PER_PIXEL;
    PxTriangleMeshDesc desc;
    desc.points.count=8;
    desc.points.stride=sizeof(PxVec3);
    desc.points.data=v;
    desc.triangles.count=12;
    desc.triangles.stride=3*sizeof(unsigned);
    desc.triangles.data=faces;
    desc.sdfDesc=field ? &sdf : nullptr;
    PxCookingParams params{PxTolerancesScale()};
    params.buildGPUData=true;
    return PxCreateTriangleMesh(params,desc,insertion);
}
}
