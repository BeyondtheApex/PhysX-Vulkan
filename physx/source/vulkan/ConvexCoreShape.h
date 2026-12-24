// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "geometry/PxConvexCoreGeometry.h"

namespace physx { namespace vk {
// Particle and rigid kernels both consume half lengths, half extents and
// radii. The shape margin belongs to the caller's collision algorithm.
inline bool coreDimensions(const PxConvexCoreGeometry& core,PxVec3& size)
{
    if(!core.isValid() || !PxIsFinite(core.getMargin())) return false;
    size=PxVec3(0);
    switch(core.getCoreType())
    {
        case PxConvexCore::ePOINT: break;
        case PxConvexCore::eSEGMENT: size.x=.5f*core.getCore<PxConvexCore::Segment>().length; break;
        case PxConvexCore::eBOX: size=.5f*core.getCore<PxConvexCore::Box>().extents; break;
        case PxConvexCore::eELLIPSOID: size=core.getCore<PxConvexCore::Ellipsoid>().radii; break;
        case PxConvexCore::eCYLINDER:
        {
            const auto& c=core.getCore<PxConvexCore::Cylinder>();
            size=PxVec3(.5f*c.height,c.radius,0);
            break;
        }
        case PxConvexCore::eCONE:
        {
            const auto& c=core.getCore<PxConvexCore::Cone>();
            size=PxVec3(.5f*c.height,c.radius,0);
            break;
        }
        default: return false;
    }
    return size.isFinite();
}
}}
