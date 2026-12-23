// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFQueue.h"
#include "SceneMeshes.h"
#include "ScenePoses.h"
#include "geometry/PxTriangleMeshGeometry.h"

namespace physx { namespace vk {
struct SdfInstance
{
    const PxTriangleMeshGeometry& geometry;
    PxTransform pose;
    float distance;
    PxU32 id,slot,material;
};

// Assemble immutable roots once for all contact managers. Queued retries
// consume the same device buffers even when the mesh pack has relocated.
class SDFMeshes
{
    struct Shape
    {
        PxVec3 scale; PxU32 pose;
        PxQuat rotation;
        PxU32 base,slot,vertices,triangles;
        PxU32 material,prefer,modifiable,pad;
    };
    struct Job
    {
        Shape shapes[2];
        PxU32 firstRoot,firstPair,manager,seed;
    };
    struct Params { PxU32 count,width,directions,limit,managers; };
    ComputePass filter,scan,assemble,expand;
    ScenePoses poses;
    PxArray<Job> jobs;
    Buffer packet,poseUpload,transforms,pairs,roots;
    PxU32 expected=0,directions=0,triangles=0,kernels=0;
    bool recorded=false;
    const SceneMeshes* owner=nullptr;
    const SceneShapeCache* poseCache=nullptr;
    PxU64 revision=0;
    VkBuffer field=VK_NULL_HANDLE;
    VkDeviceSize fieldBytes=0;
    PxU32 fieldSlots=0;
    PxU32 capacity() const { return PxMin(triangles,PxU32(roots.size/sizeof(SdfTriangle))); }
    void dispatch(VkCommandBuffer,ComputePass&,const Buffer* const*,PxU32 count,PxU32 limit);
    bool grow(Buffer&,VkDeviceSize,bool);
public:
    explicit SDFMeshes(Context& ctx):filter(ctx),scan(ctx),assemble(ctx),expand(ctx),poses(ctx) {}
    ~SDFMeshes();
    bool begin(PxU32 managers);
    bool hasEdits() const { return (kernels&SDFQueue::eMODIFIABLE)!=0; }
    bool add(const SceneMeshes&,const SceneShapeCache&,const SdfInstance&,const SdfInstance&,
             PxU32 manager,PxU32 seed,bool modifiable=false);
    bool record(VkCommandBuffer cmd,const SceneMeshes&,const SceneShapeCache&,const Buffer& atlas,PxU32 slots);
    // After the recording fence, a root shortage only requires another
    // scan and expansion. Keep the same mesh pack and field for this retry.
    bool retryRoots(VkCommandBuffer cmd,const SceneMeshes&,const Buffer& atlas,const SdfQueueStatus&);
    bool traverse(VkCommandBuffer cmd,SDFQueue& queue,const Buffer& atlas,PxU32 slots) const;
    bool ready(const Context& context) const { return recorded && &assemble.ctx==&context; }
    PxU32 managerCount() const { return jobs.size(); }
    PxU32 pairCount() const { return directions; }
    // Upper bound. The active count follows the indirect command at
    // dispatchOffset(), and is also reported by the queue at depth zero.
    PxU32 rootCount() const { return triangles; }
    PxU32 residentCount() const { return poses.residentCount(); }
    const Buffer& rootBuffer() const { return roots; }
    const Buffer& pairBuffer() const { return pairs; }
    VkDeviceSize frameOffset() const { return VkDeviceSize(directions)*(sizeof(SdfPair)+sizeof(SdfSource)); }
    VkDeviceSize overlapOffset() const { return frameOffset()+VkDeviceSize(jobs.size())*sizeof(SdfFrame); }
    VkDeviceSize dispatchOffset() const { return overlapOffset()+VkDeviceSize(jobs.size())*sizeof(SdfOverlap); }
    VkDeviceSize pairBytes() const { return dispatchOffset()+16*(1+(jobs.size()+127)/128); }
};
} }
