// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cooking/PxCooking.h"
#include "geometry/PxMeshScale.h"
#include "../../source/vulkan/MeshData.h"
#include <cmath>
#include <vector>

namespace regression { namespace mesh {
using namespace physx;
constexpr unsigned gridQueries=1057;
constexpr unsigned layers[]={6,7,31,32,33,64,65,129};
constexpr float spacing=1.f/1048576;
constexpr unsigned queryCount(bool spheres) { return gridQueries+(spheres ? sizeof(layers)/sizeof(*layers) : 0); }
constexpr unsigned sizes[]={3,38,71,129};
inline PxTriangleMesh* cook(unsigned index,bool gpu=true)
{
    const unsigned side=sizes[index],pitch=side+1;
    std::vector<PxVec3> vertices;
    std::vector<PxU32> faces;
    std::vector<PxMaterialTableIndex> materials;
    if(index==3) {
        // All projected points coincide in sphere space. Depths differ
        // by less than the cluster bias, including across batch boundaries.
        for(unsigned i=0;i<side;i++) {
            const float y=-float(i+1)*spacing;
            vertices.emplace_back(-1.f,y,-1.f);
            vertices.emplace_back(0.f,y,1.f);
            vertices.emplace_back(1.f,y,-1.f);
            faces.insert(faces.end(),{3*i,3*i+1,3*i+2});
            materials.push_back(PxMaterialTableIndex(i%7));
        }
    } else for(unsigned z=0;z<=side;z++)
        for(unsigned x=0;x<=side;x++)
        {
            const int noise=int((13*x+z*17+x*z)%23)-11;
            vertices.emplace_back(float(x)-0.5f*side,index ? noise*(1.f/64) : 0.f,float(z)-0.5f*side);
            if(x==side || z==side) continue;
            const unsigned a=x+pitch*z,b=a+pitch;
            faces.insert(faces.end(),{a,b,a+1,a+1,b,b+1});
            materials.push_back(PxMaterialTableIndex((x+2*z)%7));
            materials.push_back(PxMaterialTableIndex((5*x+z+3)%7));
        }
    PxTriangleMeshDesc desc;
    desc.points.count=PxU32(vertices.size());
    desc.points.stride=sizeof(PxVec3);
    desc.points.data=vertices.data();
    desc.triangles.count=PxU32(faces.size()/3);
    desc.triangles.stride=3*sizeof(PxU32);
    desc.triangles.data=faces.data();
    if(index!=1) {
        desc.materialIndices.data=materials.data();
        desc.materialIndices.stride=sizeof(materials[0]);
    }
    PxCookingParams params{PxTolerancesScale()};
    params.buildGPUData=gpu;
    params.suppressTriangleMeshRemapTable=index==1;
    if(index==2) params.meshPreprocessParams|=PxMeshPreprocessingFlag::eFORCE_32BIT_INDICES;
    return PxCreateTriangleMesh(params,desc);
}
inline vk::TgsVector pack(PxVec3 v,float w=0) { return {v.x,v.y,v.z,w}; }
inline vk::TgsVector pack(PxQuat q) { return {q.x,q.y,q.z,q.w}; }
inline unsigned meshIndex(unsigned i) { return i<gridQueries ? i%3 : 3; }
inline vk::MeshQuery query(unsigned i,bool spheres)
{
    const unsigned index=meshIndex(i);
    const unsigned variant=(i/3)%8;
    const PxQuat meshQ=variant&1 ? PxQuat(0.5f,0.5f,0.5f,0.5f) : PxQuat(PxIdentity);
    const PxVec3 meshPos=variant&1 ? PxVec3(3.25f,6.75f,-1.5f) : PxVec3(0);
    const PxVec3 scale=variant&2 ? PxVec3(variant&4 ? -1.35f : 1.35f,0.85f,0.75f) : PxVec3(1);
    const PxQuat scaleQ=variant&2 ? PxQuat(0,0.28f,0,0.96f) : PxQuat(PxIdentity);
    const PxMeshScale transform(scale,scaleQ);
    const float x=(float((i*37)%211)/211.f-0.5f)*(sizes[index]+2);
    const float z=(float((i*103)%197)/197.f-0.5f)*(sizes[index]+2);
    const float y=i%11==0 ? -0.35f : i%7==0 ? 1.4f : 0.287f;
    const PxVec3 center=spheres && i==24 ? PxVec3(0) : i<3 ? PxVec3(0,0.5f,0) : meshPos+meshQ.rotate(transform.transform(PxVec3(x,y,z)));
    const float radius=i<3 ? 80.f : 0.33f+float(i%9)*0.071f;
    PxVec3 ext(radius);
    if(!spheres && (i/24)%3==1) ext.x+=0.75f;
    if(!spheres && (i/24)%3==2) ext.z+=0.375f;
    vk::MeshQuery q={};
    q.minimum=pack(center-ext,0.0125f);
    q.maximum=pack(center+ext,0.02f);
    q.shapePos=pack(center,radius);
    q.shapeRotation=pack(spheres && (variant&4) ? PxQuat(0.5f,0.5f,0.5f,0.5f) : PxQuat(PxIdentity));
    q.meshPos=pack(meshPos);
    q.meshRotation=pack(meshQ);
    q.scale=pack(scale);
    q.scaleRotation=pack(scaleQ);
    // On the horizontal mesh put the center exactly on, immediately
    // inside and immediately outside the inflated radius. The face test
    // must exclude equality even when the broad bounds still touch.
    if(spheres && (i==48 || i==72 || i==96)) {
        const float height=i==48 ? 0.5f : std::nextafter(0.5f,i==72 ? 0.f : 1.f);
        const PxVec3 c(-0.125f,height,-0.125f);
        q.minimum=pack(c-PxVec3(0.46875f),0.015625f);
        q.maximum=pack(c+PxVec3(0.46875f),0.015625f);
        q.shapePos=pack(c,0.46875f);
    }
    if(index==3) {
        const float r=layers[i-gridQueries]*spacing;
        q.minimum=pack(PxVec3(-r),spacing*0.25f);
        q.maximum=pack(PxVec3(r),spacing*0.25f);
        q.shapePos=pack(PxVec3(0),r);
        q.meshPos=pack(PxVec3(0));
        q.scale=pack(PxVec3(1));
        q.meshRotation=q.shapeRotation=q.scaleRotation=pack(PxQuat(PxIdentity));
    }
    q.manager=i;
    q.meshShape=2*i+1;
    return q;
}
} }
