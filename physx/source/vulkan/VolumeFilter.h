// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "foundation/PxArray.h"
#include "PxDeformableElementFilter.h"

namespace physx {
class NpDeformableVolume;
class NpDeformableSurface;
class PxRigidActor;
class NpRigidDynamic;
namespace vk {
struct SurfaceFilterKey { PxU32 driver,vertex; };
bool collectSurfaceFilters(NpDeformableSurface&,PxArray<PxU32>&,PxU64&,
                           const PxArray<const NpRigidDynamic*>&,PxArray<SurfaceFilterKey>&);
struct RigidFilterPair
{
    size_t actor;
    PxU32 face;
    bool operator<(const RigidFilterPair& other) const
    {
        return actor==other.actor?face<other.face:actor<other.actor;
    }
};
bool collectRigidFilters(NpDeformableVolume&,PxArray<RigidFilterPair>&);
struct VolumeFilterPair
{
    PxU32 vertex,tet;
};
PxDeformableElementFilter* createVolumeFilter(const PxDeformableElementFilterData&);
void orphanRigidFilters(PxRigidActor&);
void refreshRigidFilters(NpDeformableVolume&);
bool markStaticFilters(NpDeformableVolume&,PxU32* faces);
void orphanVolumeFilters(NpDeformableVolume&);
bool collectVolumeFilters(NpDeformableVolume&,PxArray<VolumeFilterPair>& pairs,PxU32 worldFaces=0);
bool collectMixedFilters(NpDeformableSurface&,NpDeformableVolume&,PxArray<VolumeFilterPair>&);
bool sortVolumeFilters(PxArray<VolumeFilterPair>&);
} }
