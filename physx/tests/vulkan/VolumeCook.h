// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "extensions/PxTetMakerExt.h"

static inline PxDeformableVolumeMesh* cookSix(const PxCookingParams& params,const PxSimpleTriangleMesh& surface,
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

// A connected cube with a consistently oriented six-tet decomposition
// about each cell's main diagonal. It has a multi-level collision BV32.
static inline PxDeformableVolumeMesh* cookDenseVolume(const PxCookingParams& params,PxInsertionCallback& insert)
{
    PxArray<PxVec3> vertices;
    PxArray<PxU32> indices;
    constexpr PxU32 side=9,layer=side*side;
    for(PxU32 z=0;z<side;++z)
    for(PxU32 y=0;y<side;++y)
    for(PxU32 x=0;x<side;++x)
        vertices.pushBack(PxVec3(float(x),float(y),float(z))*.125f);
    constexpr PxU32 ring[]={1,1+side,side,side+layer,layer,layer+1,1};
    for(PxU32 z=0;z+1<side;++z)
    for(PxU32 y=0;y+1<side;++y)
    for(PxU32 x=0;x+1<side;++x)
    {
        const PxU32 start=x+side*y+layer*z;
        for(PxU32 j=0;j<6;++j)
        {
            indices.pushBack(start);
            indices.pushBack(start+ring[j]);
            indices.pushBack(start+ring[j+1]);
            indices.pushBack(start+1+side+layer);
        }
    }
    PxTetrahedronMeshDesc mesh(vertices,indices);
    PxDeformableVolumeSimulationDataDesc mapping;
    return PxCreateDeformableVolumeMesh(params,mesh,mesh,mapping,insert);
}

static inline PxDeformableVolumeMesh* cookSelfVolume(const PxCookingParams& params,PxInsertionCallback& insert)
{
    // Separated at rest. The tip approaches the z=0 face after positioning.
    PxArray<PxVec3> vertices;
    PxArray<PxU32> indices;
    vertices.pushBack(PxVec3(0));
    vertices.pushBack(PxVec3(1,0,0));
    vertices.pushBack(PxVec3(0,1,0));
    vertices.pushBack(PxVec3(0,0,1));
    vertices.pushBack(PxVec3(3.25f,.25f,0));
    vertices.pushBack(PxVec3(3.5f,.25f,-.5f));
    vertices.pushBack(PxVec3(3.25f,0,-.5f));
    vertices.pushBack(PxVec3(3.25f,.25f,-.5f));
    for(PxU32 i=0;i<8;++i) indices.pushBack(i);
    PxTetrahedronMeshDesc mesh(vertices,indices);
    return PxCreateDeformableVolumeMesh(params,mesh,mesh,PxDeformableVolumeSimulationDataDesc(),insert);
}

static inline void placeSelfVolume(PxDeformableVolume& body,PxU32 mode,PxVec4* pos,PxVec4* vel)
{
    body.getShape()->setRestOffset(.0078125f);
    if(mode<40 && (mode&4)) body.setSelfCollisionFilterDistance(4.f);
    for(PxU32 i=0;i<body.getSimulationMesh()->getNbVertices();++i)
        if(pos[i].x>2.f)
        {
            pos[i].x-=3.f;
            pos[i].z-=.00390625f;
            vel[i].x=.0625f;
        }
}

static inline PxDeformableElementFilter* createSelfFilter(PxPhysics& physics,PxDeformableVolume& body,bool wildcard)
{
    const auto& mesh=*body.getCollisionMesh();
    if(mesh.getNbTetrahedrons()!=2) return nullptr;
    const auto* ids=mesh.getTetrahedrons();
    const PxU32 first=mesh.getTetrahedronMeshFlags().isSet(PxTetrahedronMeshFlag::e16_BIT_INDICES)?
        *static_cast<const PxU16*>(ids):*static_cast<const PxU32*>(ids);
    PxU32 tip=mesh.getVertices()[first].x>2?0u:1u;
    PxU32 indices[]={tip,1-tip};
    PxU32 counts[]={1,wildcard?0u:1u};
    PxDeformableElementFilterData data;
    for(PxU32 i=0;i<2;++i)
    {
        data.actor[i]=&body;
        data.groupElementCounts[i].count=1;
        data.groupElementCounts[i].stride=4;
        data.groupElementCounts[i].data=counts+i;
        data.groupElementIndices[i].count=counts[i];
        data.groupElementIndices[i].stride=4;
        data.groupElementIndices[i].data=indices+i;
    }
    return physics.createDeformableElementFilter(data);
}
