// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsBodies.h"

namespace physx { namespace vk {
// References the rigid solver's current device buffers only while recording.
// Table layout: sparse nodes, eight rows per solver body, two impulse rows.
class VolumeIsland final : public ComputePass, public PxUserAllocated
{
    struct Push { PxU32 total,start,capacity,outputBase,pgs,width,stage; } p={};
    VkDescriptorSet iteration=VK_NULL_HANDLE;
    VkCommandBuffer target=VK_NULL_HANDLE;
    Buffer table;
    void dispatch(PxU32 stage);
public:
    explicit VolumeIsland(Context& context):ComputePass(context) {}
    ~VolumeIsland() { table.destroy(device); }
    bool prepare(TgsBodies& solver);
    const Buffer& buffer() const { return table; }
    PxU32 nodes() const { return p.capacity; }
    PxU32 slots() const { return p.total; }
    void snapshot() { dispatch(1); }
    void apply() { dispatch(2); }
    void applyAnchors() { dispatch(3); }
    void refresh() { dispatch(4); }
};
} }
