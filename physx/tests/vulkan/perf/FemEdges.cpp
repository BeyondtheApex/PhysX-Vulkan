// SPDX-License-Identifier: Apache-2.0
// CPU-only regression of actual host topology construction, no GPU context.
#include <PxPhysicsAPI.h>
#include "GuTriangleMesh.h"
#include <cstdio>
#include <vector>
#ifdef TEST_CUDA
#include "PxgFEMCloth.h"
#include "PxsDeformableSurfaceMaterialCore.h"
#include "CmVirtualAllocatorCallback.h"
#else
#include "vulkan/SurfaceTopology.h"
#endif
using namespace physx;

static bool test(PxPhysics& physics,PxU32 height,bool permute)
{
    constexpr PxU32 width=256;
    const PxU32 n=width*height;
    // Interleave columns from four disjoint index ranges. At 131072
    // vertices, two neighbors of a common vertex can differ by 32768
    // and give two different edges exactly the same 32-bit key.
    auto id=[&](PxU32 x,PxU32 y){
        const PxU32 order[]={2,0,1,3};
        return permute?(order[x%4]*height+y)*(width/4)+x/4:y*width+x;
    };
    std::vector<PxVec3> points(n);
    std::vector<PxU32> indices;
    for(PxU32 y=0;y<height;++y)
    for(PxU32 x=0;x<width;++x)
    {
        const PxU32 v=id(x,y);
        points[v]=PxVec3(float(x),float(y),0)*.125f;
        if(x+1<width && y+1<height)
            indices.insert(indices.end(),{v,id(x+1,y),id(x,y+1),id(x+1,y),id(x+1,y+1),id(x,y+1)});
    }
    PxTriangleMeshDesc d;
    d.points={points.data(),sizeof(PxVec3),n};
    d.triangles={indices.data(),3*sizeof(PxU32),PxU32(indices.size()/3)};
    PxCookingParams config(physics.getTolerancesScale());
    config.buildGPUData=true;
    config.meshPreprocessParams|=PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
    auto* mesh=PxCreateTriangleMesh(config,d,physics.getPhysicsInsertionCallback());
    if(!mesh || mesh->getNbVertices()!=n || mesh->getNbTriangles()!=d.triangles.count)
    {
        PX_RELEASE(mesh);
        return false;
    }
    const auto& source=static_cast<const Gu::TriangleMesh&>(*mesh);
    const auto triangles=d.triangles.count;
    // Each triangle contributes three incidences, each boundary edge one.
    // The remaining incidences belong to pairs of neighboring triangles.
    const PxU32 expected=(3*triangles-2*(width+height-2))/2;
#ifdef TEST_CUDA
    struct Host final : Cm::VirtualAllocatorCallback
    {
        void* allocate(size_t bytes,int,const char*,int) override { return PX_ALLOC(bytes,"FemEdges"); }
        void deallocate(void* p) override { PX_FREE(p); }
    } host;
    PxgFEMCloth cloth={};
    std::vector<float> friction(n);
    std::vector<PxU16> materials(triangles);
    std::vector<uint4> faces(triangles);
    cloth.mDynamicFrictions=friction.data();
    cloth.mTriangleVertexIndices=faces.data();
    cloth.mMaterialIndices=materials.data();
    PxArray<uint2> trianglePairs;
    PxArray<uint4> vertices;
    PxsDeformableSurfaceMaterialData mat={};
    PxU16 handle=0;
    const auto actual=PxgFEMClothUtil::initialTriangleData(cloth,trianglePairs,vertices,&source,&handle,&mat,1,host);
    host.deallocate(cloth.mTrianglesWithActiveEdges);
    const bool ok=trianglePairs.size()==actual && vertices.size()==actual;
#else
    vk::SurfaceTopology model;
    const vk::SurfaceMaterial mat={{1024,.3f,.01f,.1f},1,.05f};
    const bool ok=model.cook(source,&mat,1,false) && model.shared.count()+model.bending.count()==model.pairs;
    const auto actual=model.pairs;
#endif
    mesh->release();
    std::printf("vertices=%u triangles=%u permute=%d expected=%u actual=%u ok=%d\n",n,triangles,
                int(permute),expected,actual,int(ok && expected==actual));
    return ok && expected==actual;
}
int main()
{
    PxDefaultAllocator alloc;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,alloc,errors);
    if(!foundation) return 2;
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    bool ok=physics!=nullptr;
    if(physics)
    {
        ok&=test(*physics,256,true);
        ok&=test(*physics,512,false);
        ok&=test(*physics,512,true);
        physics->release();
    }
    foundation->release();
    return ok?0:1;
}
