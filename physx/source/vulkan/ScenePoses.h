// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "SceneShapeCache.h"
#include "PrimitiveData.h"
#include "foundation/PxTransform.h"

namespace physx { namespace vk {
// One transform per element in the current narrow phase. The first range
// contains SDK edits, static and kinematic poses. The second range is
// gathered on the device from the preceding solve.
class ScenePoses
{
    static constexpr PxU32 deviceBit=1u<<31;
    struct Reference { PxU32 source; float distance; };
    struct Params { PxU32 hostCount,residentCount,rowSize; };
    ComputePass gather;
    PxArray<PxU32> indices,used;
    PxArray<PrimitiveTransform> host;
    PxArray<Reference> resident;
    template<typename T> static bool append(PxArray<T>& list,const T& value)
    {
        if(list.size()==list.capacity() && !list.reserve(PxMax(16u,list.size()*2))) return false;
        list.pushBack(value);
        return true;
    }
public:
    explicit ScenePoses(Context& ctx) : gather(ctx) {}
    void begin();
    bool collect(const SceneShapeCache& cache,PxU32 id,const PxTransform& pose,float distance);
    // Raw range and ordinal, valid only after successful collect().
    PxU32 rangeIndex(PxU32 id) const { return indices[id]; }
    PxU32 transform(PxU32 id) const
    {
        const PxU32 entry=indices[id];
        return (entry&deviceBit) ? host.size()+(entry&~deviceBit) : entry;
    }
    PxU32 count() const { return used.size(); }
    PxU32 residentCount() const { return resident.size(); }
    VkDeviceSize bytes() const { return VkDeviceSize(count())*sizeof(PrimitiveTransform); }
    VkDeviceSize uploadBytes() const
    {
        return VkDeviceSize(host.size())*sizeof(PrimitiveTransform)+VkDeviceSize(resident.size())*sizeof(Reference);
    }
    bool record(VkCommandBuffer target,const SceneShapeCache& cache,const Buffer& upload,const Buffer& poses);
};
} }
