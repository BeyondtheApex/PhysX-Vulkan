// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "foundation/PxSimpleTypes.h"

namespace physx {
class PxScene;
class PxDeformableVolumeMaterial;
class PxDeformableSurfaceMaterial;
namespace vk {
class Context;

// Resolve live shape references against the scene's most recent material
// events. Do not read the mutable global material to assemble solver data.
struct DeformableMaterials
{
    struct Volume
    {
        float young,poisson,damping;
        PxU32 model;
        float friction,threshold,lowLimit,highLimit;
    };
    struct Surface
    {
        float young,poisson,damping,friction,thickness,bendingStiffness,bendingDamping;
    };
    static bool snapshot(PxScene&,Context&,const PxDeformableVolumeMaterial&,Volume&);
    static bool snapshot(PxScene&,Context&,const PxDeformableSurfaceMaterial&,Surface&);
};
} }
