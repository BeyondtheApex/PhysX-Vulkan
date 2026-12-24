// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "foundation/PxArray.h"
#include "foundation/PxVec4.h"

namespace physx {
namespace Gu { class TriangleMesh; }
namespace vk {
struct SurfaceMaterial
{
    PxVec4 membrane; // Young's modulus, Poisson's ratio, thickness, elasticity damping
    float stiffness,bendingDamping,friction=0,rest=0;
};
struct SurfaceBatch
{
    PxArray<PxU32> words,ends;
    PxU32 copies=0;
    PxU32 count() const { return ends.empty()?0:ends.back(); }
};
// Cook once from the same immutable mesh and material data used by the
// stock host. No vertex state is read back from the simulation.
struct SurfaceTopology
{
    SurfaceBatch membrane,shared,bending;
    PxArray<PxU32> damping;
    // First triangle slots in mesh order, then in membrane solve order.
    PxArray<PxU16> slots;
    PxArray<float> contact;
    PxU32 triangles=0,pairs=0;
    bool cook(const Gu::TriangleMesh&,const SurfaceMaterial*,PxU32 count,bool flatten,const SurfaceMaterial* rest=nullptr);
};
} }
