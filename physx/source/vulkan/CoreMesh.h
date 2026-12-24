// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneMeshes.h"
#include "ScenePoses.h"
#include "ConvexCoreShape.h"
#include "geometry/PxTriangleMeshGeometry.h"
#include "geometry/PxHeightFieldGeometry.h"

namespace physx { namespace vk {
// The convex-core mesh kernel emits up to sixteen patches of four contacts.
// It has no PCM history or triangle-index stream. The compact report and
// solver path are shared with mesh-mesh contacts.
class CoreMesh final : public ComputePass
{
    struct Job
    {
        PxVec3 size; PxU32 type;
        PxVec3 scale; float margin;
        PxQuat rotation;
        PxU32 base,core,mesh,flip;
        PxU32 manager,first,second,seed;
    };
    ComputePass fieldPass;
    ScenePoses poses;
    PxArray<Job> jobs;
    Buffer input,upload,transforms,output;
    PxU32 expected=0,fields=0;
    bool reserve(Buffer& buffer,VkDeviceSize bytes,bool host);
public:
    static constexpr PxU32 stride=16*(2+16*5);
    explicit CoreMesh(Context& context):ComputePass(context),fieldPass(context),poses(context) {}
    ~CoreMesh();
    bool reset(PxU32 count);
    ComputePass& owner() { return fields==size() ? fieldPass : *this; }
    struct Instance { PxTransform pose; float distance; PxU32 id,material; };
    bool add(const SceneMeshes& geometry,const SceneShapeCache& cache,
             const PxConvexCoreGeometry& core,const PxGeometry& surface,
             Instance a,Instance b,PxU32 manager,PxU32 seed,bool flip);
    bool record(VkCommandBuffer target,const SceneMeshes& geometry,const SceneShapeCache& cache);
    PxU32 size() const { return jobs.size(); }
    const Buffer& result() const { return output; }
};
}}
