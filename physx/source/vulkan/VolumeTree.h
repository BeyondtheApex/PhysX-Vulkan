// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "foundation/PxArray.h"

namespace physx {
namespace Gu { struct BV32DataPacked; }
namespace vk {

// A node and each of its occupied slots have two float4 bounds rows.
// Root at zero. Slots follow the packed nodes in their original order.
class VolumeTree final : public ComputePass
{
    struct Push
    {
        PxU32 vertices,tets,nodes,edges;
        PxU32 offset,first,count,row;
        PxU32 speculative;
        float contact;
    } p={};
    PxArray<PxU32> ends;
    Buffer input,upload,bounds;
public:
    explicit VolumeTree(Context& context):ComputePass(context) {}
    ~VolumeTree();
    bool build(PxU32 vertices,PxU32 tets,const void* indices,bool narrow,PxU32 count,const Gu::BV32DataPacked* nodes);
    bool refit(VkCommandBuffer,const Buffer& state,PxU32 offset,const Buffer& work,bool speculative,float margin);
    void complete();
    const Buffer& boxes() const { return bounds; }
    const Buffer& topology() const { return input; }
    PxU32 nodeCount() const { return p.nodes; }
    PxU32 slotCount() const { return p.edges; }
    PxU32 vertexCount() const { return p.vertices; }
    PxU32 tetCount() const { return p.tets; }
    PxU32 depth() const { return ends.size(); }
};
} }
