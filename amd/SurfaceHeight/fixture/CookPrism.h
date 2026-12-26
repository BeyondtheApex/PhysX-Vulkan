// SPDX-License-Identifier: Apache-2.0
#pragma once

// QuickHull can merge features at the GPU limits. Supply the exact 64
// vertices, 96 edges and 32-sided caps to the SDK cook for this boundary.
static PxConvexMesh* cookMaxPrism(PxPhysics& physics,const PxVec3* v)
{
    PxHullPolygon faces[34]={};
    PxU32 indices[192];
    faces[0]={{0,-1,0,-0.5f},32,0};
    faces[1]={{0,1,0,-0.5f},32,32};
    for(unsigned i=0;i<32;++i)
    {
        const unsigned j=(i+1)%32,k=64+4*i;
        indices[i]=i;
        indices[32+i]=63-i;
        indices[k]=i; indices[k+1]=i+32; indices[k+2]=j+32; indices[k+3]=j;
        const PxPlane p(v[i],v[i+32],v[j+32]);
        faces[2+i]={{p.n.x,p.n.y,p.n.z,p.d},4,PxU16(k)};
    }
    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData=true;
    PxConvexMeshDesc desc;
    desc.points.count=64; desc.points.stride=sizeof(*v); desc.points.data=v;
    desc.polygons.count=34; desc.polygons.stride=sizeof(*faces); desc.polygons.data=faces;
    desc.indices.count=192; desc.indices.stride=sizeof(*indices); desc.indices.data=indices;
    auto* mesh=PxCreateConvexMesh(params,desc,physics.getPhysicsInsertionCallback());
    if(mesh && !mesh->isGpuCompatible()) { mesh->release(); return nullptr; }
    return mesh;
}
