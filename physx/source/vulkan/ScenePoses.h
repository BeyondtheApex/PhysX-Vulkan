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
    bool reuseReferences=false;
    template<typename T> static bool append(PxArray<T>& list,const T& value)
    {
        if(list.size()==list.capacity() && !list.reserve(PxMax(16u,list.size()*2))) return false;
        list.pushBack(value);
        return true;
    }
public:
    explicit ScenePoses(Context& ctx) : gather(ctx) {}
    void begin();

    // Only for the previous complete, ordered, simple primitive table.
    // range is its original host/device ordinal for this exact element ID.
    // Each range was numbered by first appearance. Validate still-current
    // entries once, inline with the live manager/ID comparison.
    struct Cursor { PxU32 host=0,resident=0; };
    template<class Cache>
    PX_FORCE_INLINE bool refreshOne(Cursor& pos,const SceneShapeCache& cache,Cache& transforms,
                                    const float* distances,PxU32 id,PxU32 range)
    {
        if(range&deviceBit)
        {
            const PxU32 dst=range&~deviceBit;
            if(dst<pos.resident) return true;
            if(dst!=pos.resident || dst>=resident.size()) return false;
            const auto& ref=resident[dst];
            const auto& pose=transforms.getTransformCache(id).transform;
            // Validate both links before dereferencing the result. Use
            // the prior reference to break the dependent indices[id] load.
            if(!cache.published || id>=cache.indices.size() || ref.source>=cache.active.size() ||
               cache.indices[id]!=ref.source || cache.active[ref.source]!=id ||
               std::memcmp(&ref.distance,distances+id,sizeof(float))) return false;
            const auto& last=cache.result(ref.source);
            if(std::memcmp(&last.rotation,&pose.q,sizeof(PxQuat)) ||
               std::memcmp(last.position,&pose.p,sizeof(PxVec3))) return false;
            ++pos.resident;
        }
        else
        {
            if(range<pos.host) return true;
            if(range!=pos.host || range>=host.size()) return false;
            const auto& pose=transforms.getTransformCache(id).transform;
            if(cache.matchPose(id,pose)!=PX_MAX_U32) return false;
            host[range]={{pose.q.x,pose.q.y,pose.q.z,pose.q.w},
                         {pose.p.x,pose.p.y,pose.p.z,distances[id]}};
            ++pos.host;
        }
        return true;
    }
    // collect() appends each element exactly once in first-encounter
    // order. With an unchanged registration the endpoints and their
    // ordinals cannot change. Revisit the unique elements directly and
    // still check every live transform, distance and reverse mapping.
    template<class Cache>
    bool refreshRegistered(const SceneShapeCache& cache,Cache& transforms,const float* distances,PxU32 limit)
    {
        Cursor cursor;
        for(PxU32 id:used)
        {
            if(id>=limit || id>=indices.size()) return false;
            const PxU32 range=indices[id];
            if(range!=((range&deviceBit) ? (deviceBit|cursor.resident) : cursor.host) ||
               !refreshOne(cursor,cache,transforms,distances,id,range)) return false;
        }
        return finishRefresh(cursor);
    }
    bool finishRefresh(const Cursor& pos)
    {
        reuseReferences=pos.host==host.size() && pos.resident==resident.size();
        return reuseReferences;
    }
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
