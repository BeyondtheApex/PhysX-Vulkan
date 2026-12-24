// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeMotion.h"
#include "PxDeformableVolumeFlag.h"

namespace physx { namespace vk {

// Collision and simulation attachments can be replaced independently.
// The actor owns the device arrays. The packed solver state also holds
// private rotations and wake data and may have a shorter lifetime.
class VolumeStreams
{
    Context& ctx;
    Buffer collision,rest,position,velocity;
    bool allocate(PxU32 count,Buffer& a,Buffer& b);
    bool transfer(VkCommandBuffer cmd,const Buffer& packed,VolumeLayout l,
                  PxU32 mask,bool toPacked,bool includeRest) const;
public:
    explicit VolumeStreams(Context& context):ctx(context) { ctx.acquireReference(); }
    VolumeStreams(const VolumeStreams&)=delete;
    VolumeStreams& operator=(const VolumeStreams&)=delete;
    ~VolumeStreams();
    bool attachCollision(PxU32 count) { return allocate(count,collision,rest); }
    bool attachSimulation(PxU32 count) { return allocate(count,position,velocity); }
    void detachCollision();
    void detachSimulation();
    const Buffer* get(PxDeformableVolumeDataFlag::Enum which) const;
    // Host staging layout is simulation x, simulation v, collision x and
    // rest x. All offsets are stable, even when only some flags are set.
    bool upload(VkCommandBuffer cmd,const Buffer& staging,PxU32 mask) const;
    bool download(VkCommandBuffer cmd,const Buffer& staging,PxU32 mask) const;
    // Import only dirty streams after the initial full import. Export from
    // committed state so a rejected solve leaves the actor data intact.
    bool gather(VkCommandBuffer cmd,const Buffer& state,VolumeLayout l,PxU32 mask) const;
    bool publish(VkCommandBuffer cmd,const Buffer& state,VolumeLayout l) const;
};
} }
