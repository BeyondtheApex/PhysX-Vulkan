// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "foundation/PxArray.h"
#include "PxDeformableElementFilter.h"

namespace physx {
class NpDeformableVolume;
namespace vk {
struct VolumeFilterPair
{
    PxU32 vertex,tet;
};
PxDeformableElementFilter* createVolumeFilter(const PxDeformableElementFilterData&);
void orphanVolumeFilters(NpDeformableVolume&);
bool collectVolumeFilters(NpDeformableVolume&,PxArray<VolumeFilterPair>& pairs,PxU32 worldFaces=0);
bool sortVolumeFilters(PxArray<VolumeFilterPair>&);
} }
