// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeMotion.h"
#include "foundation/PxArray.h"
#include "foundation/PxQuat.h"
#include "foundation/PxVec4.h"

namespace physx {
class PxDeformableVolumeMesh;
namespace vk {

// Snapshot cooked geometry at attachment, with material indices in shape
// order. The snapshot owns its data. No mesh pointers survive compilation.
class VolumePlan
{
    PxArray<PxU32> words;
    VolumeSchedule plan={};
    VolumeLayout geometry={};
public:
    struct Material
    {
        float young,poisson,damping;
        PxU32 model;
    };
    bool build(const PxDeformableVolumeMesh& asset,const Material* materials,PxU32 count,
               const PxQuat& rotation,PxU64 maxBufferBytes);
    // Build a single-body input. Geometry counts and Jacobi scale are
    // supplied by the plan. Per-frame targets must match the vertex count.
    bool write(void* destination,PxU64 bytes,VolumeLayout::Body body,
               const PxVec4* targets=nullptr,PxU32 count=0) const;
    const VolumeLayout& layout() const { return geometry; }
    const VolumeSchedule& schedule() const { return plan; }
};
} }
