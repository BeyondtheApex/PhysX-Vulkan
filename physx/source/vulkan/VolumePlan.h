// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeMotion.h"
#include "DeformableMaterials.h"
#include "foundation/PxArray.h"
#include "foundation/PxQuat.h"
#include "foundation/PxVec4.h"

namespace physx {
class PxDeformableVolumeMesh;
class PxShape;
class PxDeformableVolumeAuxData;
class PxTetrahedronMesh;
namespace vk {

// Snapshot cooked geometry at attachment, with material indices in shape
// order. The snapshot owns its data. No mesh pointers survive compilation.
class VolumePlan
{
    friend class SceneVolumes;
    PxArray<PxU32> words;
    PxArray<PxU16> materialSlots;
    VolumeSchedule plan={};
    VolumeLayout geometry={};
    void setGeometry(VolumeLayout::Body& body) const;
public:
    using Material=DeformableMaterials::Volume;
    // Update the host attachment snapshot after a scene sync. Validate all
    // referenced slots before changing any packed coefficient.
    bool refresh(const Material* materials,PxU32 count);
    bool refresh(PxScene& scene,Context& context,const PxShape& shape);
    bool build(const PxDeformableVolumeMesh& asset,const Material* materials,PxU32 count,
               const PxQuat& rotation,PxU64 maxBufferBytes);
    bool build(const PxDeformableVolumeAuxData* auxiliary,const PxTetrahedronMesh* simulation,
               const PxTetrahedronMesh* collision,const Material* materials,PxU32 count,
               const PxQuat& rotation,PxU64 maxBufferBytes);
    // Build a single-body input. Geometry counts and Jacobi scale are
    // supplied by the plan. Per-frame targets must match the vertex count.
    bool write(void* destination,PxU64 bytes,VolumeLayout::Body body,
               const PxVec4* targets=nullptr,PxU32 count=0) const;
    const VolumeLayout& layout() const { return geometry; }
    const VolumeSchedule& schedule() const { return plan; }
};
} }
