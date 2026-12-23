// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "MeshData.h"
#include "SceneShapeCache.h"

namespace physx { namespace vk {

// One descriptor per distinct element, shared by all its contact managers.
// For a surface, base and prior are offsets in the current/previous mesh
// pack. For a primitive they are MeshQuery::hull values (one based).
struct alignas(16) MeshInstance
{
    PxU32 id,material,base,prior;
    TgsVector scale,rotation;
    TgsVector centerRadius,extentHeight; // unscaled hull COM, scaled internal extent
    float distance;
    PxU32 source,pad[2]; // dense RigidShapeResult index, or UINT_MAX for an SDK edit
    RigidShapeResult sdk;
};

struct MeshJob
{
    PxU32 shape,surface,manager,previous; // prior query index + 1
    PxU32 seed,flip,pad[2];
};

// The previous device query stream and contact manifold must be published
// together. A midphase retry reuses exactly the same prepared queries.
class SceneMeshQueries
{
    ComputePass build;
    Buffer upload,instances,current,previous;
    PxArray<MeshInstance> mirror;
    PxArray<PxU32> indices;
    PxArray<VkBufferCopy> regions;
    PxArray<MeshJob> jobs;
    PxU32 priorCount=0,retained=0,count=0,expected=0,deviceCount=0;
    bool recorded=false;
    VkDeviceSize changes=0;
    struct Params { PxU32 pairs,jobBase,rowSize; float lengthScale; };
    bool grow(Buffer&,VkDeviceSize,bool host);
    void dirty(VkDeviceSize offset,VkDeviceSize bytes);
public:
    explicit SceneMeshQueries(Context& ctx) : build(ctx) {}
    ~SceneMeshQueries();
    bool begin(PxU32 pairs);
    PxU32 find(PxU32 id) const { return id<indices.size() ? indices[id] : PX_MAX_U32; }
    bool add(MeshInstance instance,const SceneShapeCache& cache,const PxTransform& pose,const PxBounds3* bounds);
    bool pair(const MeshJob& job);
    bool record(VkCommandBuffer cmd,const SceneShapeCache& cache,float lengthScale);
    bool publish();
    const Buffer& queries() const { return current; }
    PxU32 residentCount() const { return deviceCount; }
    VkDeviceSize uploadBytes() const { return changes+jobs.size()*VkDeviceSize(sizeof(MeshJob)); }
};
} }
