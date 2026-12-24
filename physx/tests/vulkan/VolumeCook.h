// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "extensions/PxTetMakerExt.h"

static PxDeformableVolumeMesh* cookSix(const PxCookingParams& params,const PxSimpleTriangleMesh& surface,
                                      PxInsertionCallback& insert,PxU32 resolution,bool duplicate)
{
    PxArray<PxVec3> vertices,simVertices;
    PxArray<PxU32> indices,simIndices;
    if(!PxTetMaker::createConformingTetrahedronMesh(surface,vertices,indices,true)) return nullptr;
    PxTetrahedronMeshDesc collision(vertices,indices);
    PxArray<PxI32> mapping;
    mapping.resize(vertices.size());
    if(!PxTetMaker::createVoxelTetrahedronMesh(collision,resolution,simVertices,simIndices,mapping.begin(),nullptr,6))
        return nullptr;
    if(duplicate)
    {
        // Repeat the last voxel twice. The original vertex-to-tet
        // mappings stay valid, but cooking must emit partition nine.
        const PxU32 end=simIndices.size();
        if(end<24) return nullptr;
        simIndices.resize(end+48);
        for(PxU32 i=0;i<48;++i) simIndices[end+i]=simIndices[end-24+i%24];
    }
    PxTetrahedronMeshDesc simulation(simVertices,simIndices,PxTetrahedronMeshDesc::eHEX_MESH,6);
    PxDeformableVolumeSimulationDataDesc remap(mapping);
    return PxCreateDeformableVolumeMesh(params,simulation,collision,remap,insert);
}
