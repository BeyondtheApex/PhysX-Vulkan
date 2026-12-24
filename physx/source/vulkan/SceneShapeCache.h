// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Context.h"
#include "RigidShapeData.h"
#include "foundation/PxBounds3.h"
#include "foundation/PxTransform.h"
#include <cstring>

namespace physx { namespace vk {
// Owned by the Vulkan broad phase or the dynamics context. Results stay on
// the device until the next broadphase submission has finished. A host
// copy is also needed for scene queries and the SDK transform cache.
struct SceneShapeCache
{
    Buffer gpu,host;
    PxArray<PxU32> active,indices;
    bool published=false;

    void swap(SceneShapeCache& other)
    {
        PxSwap(gpu,other.gpu);
        PxSwap(host,other.host);
        active.swap(other.active);
        indices.swap(other.indices);
        PxSwap(published,other.published);
    }

    void destroy(VkDevice device)
    {
        gpu.destroy(device);
        host.destroy(device);
    }
    void invalidate(PxU32 id)
    {
        if(id<indices.size()) indices[id]=PX_MAX_U32;
    }
    PxU32 find(PxU32 id) const
    {
        if(!published || id>=indices.size()) return PX_MAX_U32;
        const PxU32 index=indices[id];
        return index<active.size() && active[index]==id ? index : PX_MAX_U32;
    }
    const RigidShapeResult& result(PxU32 index) const
    {
        return static_cast<const RigidShapeResult*>(host.mapped)[index];
    }
    PxU32 matchPose(PxU32 id,const PxTransform& pose) const
    {
        const PxU32 index=find(id);
        if(index==PX_MAX_U32) return index;
        const auto& last=result(index);
        // Bounds alone cannot distinguish rotations of a symmetric object.
        return !std::memcmp(&last.rotation,&pose.q,sizeof(PxQuat)) &&
               !std::memcmp(last.position,&pose.p,sizeof(PxVec3)) ? index : PX_MAX_U32;
    }
    PxU32 match(PxU32 id,const PxBounds3& bounds) const
    {
        const PxU32 index=find(id);
        // Actor edits, origin rebasing and kinematic updates can all
        // supersede a solver output before its leaf is submitted.
        static_assert(sizeof(PxBounds3)==24,"bounds layout");
        if(index!=PX_MAX_U32 && !std::memcmp(result(index).minimum,&bounds,sizeof(bounds))) return index;
        return PX_MAX_U32;
    }
};
} }
