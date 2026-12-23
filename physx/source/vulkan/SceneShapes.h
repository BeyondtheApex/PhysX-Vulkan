// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "SceneShapeCache.h"
#include "foundation/PxHashMap.h"

namespace physx {
class PxsRigidBody;
struct PxsShapeCore;
class PxConvexMesh;
namespace vk {
class SceneShapes
{
    struct Owner { PxU32 node=PX_MAX_U32; const PxConvexMesh* hull=nullptr; };
    struct Hull { PxU32 block,users; };
    struct Params { PxU32 capacity,count,vertices,rowSize,firstDynamic,total,shapeCapacity,status; };
    ComputePass pass;
    SceneShapeCache& cache;
    SceneShapeCache saved;
    bool writing=false;
    PxArray<Owner> owners;
    PxHashMap<const PxConvexMesh*,Hull> hulls;
    PxArray<PxU32> freeBlocks,edited;
    PxArray<RigidShape> descriptors;
    PxArray<const PxConvexMesh*> newHulls;
    PxArray<VkBufferCopy> regions;
    PxU32 blocks=0;
    Buffer shapes,points,previousShapes,previousPoints;
    bool grow(Buffer& buffer,VkDeviceSize bytes,Buffer* previous=nullptr,bool host=false);
    bool describe(PxU32 id,PxU32 node,const PxsShapeCore& shape);
public:
    SceneShapes(Context& ctx,SceneShapeCache& output) : pass(ctx),cache(output),hulls(0) {}
    ~SceneShapes();
    void invalidate(PxU32 id);
    void begin();
    void beginWrite();
    void finishWrite(bool submitted,bool success);
    bool collect(const PxsRigidBody& rigid,PxU32 node);
    bool record(VkCommandBuffer target,const Buffer& scene,PxU32 capacity,PxU32 firstDynamic,PxU32 total,
                VkBuffer writeStatus=VK_NULL_HANDLE);
    PxU32 publish();
    const SceneShapeCache& output() const { return cache; }
};
} }
