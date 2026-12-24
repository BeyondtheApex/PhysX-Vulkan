// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsBodies.h"

namespace physx { namespace vk {
class SceneArticulations;
// References the rigid solver's current device buffers only while recording.
// Table layout: sparse nodes, eight rows per solver body, two impulse rows.
// Articulation links follow regular slots, then nine response rows per link.
class VolumeIsland final : public ComputePass, public PxUserAllocated
{
    struct Push { PxU32 total,start,capacity,outputBase,pgs,width,stage,slots; } p={};
    VkDescriptorSet iteration=VK_NULL_HANDLE;
    VkCommandBuffer target=VK_NULL_HANDLE;
    Buffer table;
    SceneArticulations* trees=nullptr;
    ComputePass linkPass;
    void linkDispatch(PxU32 stage);
    void dispatch(PxU32 stage,bool particles=false);
public:
    explicit VolumeIsland(Context& context):ComputePass(context),linkPass(context) {}
    ~VolumeIsland() { table.destroy(device); }
    bool prepare(TgsBodies& solver,SceneArticulations* links=nullptr,
                 const Buffer* prescribedStatus=nullptr,PxU32 capacity=0);
    const Buffer& buffer() const { return table; }
    PxU32 nodes() const { return p.capacity; }
    bool hasLinks() const { return trees!=nullptr; }
    PxU32 slots() const { return p.slots; }
    bool snapshot(bool clear=true,bool sharedVelocity=false);
    void apply(bool particles=false) { dispatch(2,particles); }
    void applyAnchors(bool particles=false) { dispatch(3,particles); }
    bool refresh() { return snapshot(false); }
};
} }
