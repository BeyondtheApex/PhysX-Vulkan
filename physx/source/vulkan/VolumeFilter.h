// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "foundation/PxArray.h"
#include "PxDeformableElementFilter.h"

namespace physx {
class NpDeformableVolume;
class PxRigidActor;
namespace vk {
struct VolumeFilterPair
{
    PxU32 vertex,tet;
};
PxDeformableElementFilter* createVolumeFilter(const PxDeformableElementFilterData&);
void orphanRigidFilters(PxRigidActor&);
void refreshStaticFilters(NpDeformableVolume&);
bool markStaticFilters(NpDeformableVolume&,PxU32* faces);
void orphanVolumeFilters(NpDeformableVolume&);
bool collectVolumeFilters(NpDeformableVolume&,PxArray<VolumeFilterPair>& pairs,PxU32 worldFaces=0);
bool sortVolumeFilters(PxArray<VolumeFilterPair>&);
} }
