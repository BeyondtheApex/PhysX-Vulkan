// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneRead.h"

namespace physx { namespace vk {
class SceneShapes;
class SceneArticulationRead;

class SceneArticulationUpdate final : public SceneReadPass, public PxUserAllocated
{
    struct Params
    {
        PxU32 count,capacity,indices,status;
        PxU32 trees,output,input,width;
        PxU32 automatic,stage,operation,destination,results,groups;
        float gx,gy,gz;
    };
    Buffer matrices,localPacket;
    VkDescriptorSet stateSet=VK_NULL_HANDLE;
    // Only the scene's primary pass owns slots. Each outstanding read
    // retains its own snapshot, scratch, command buffer and descriptors.
    PxArray<SceneArticulationUpdate*> slots;
    bool record(NpScene&,SceneArticulationRead&,SceneShapes&,const PxVulkanArticulationCompute*,bool);
    bool init();
    bool pack(const SceneArticulationRead&,SceneShapes&,const Params&);
    void publish(NpScene&,SceneArticulationRead&,const Params&);
public:
    explicit SceneArticulationUpdate(Context& ctx) : SceneReadPass(ctx) {}
    ~SceneArticulationUpdate();
    bool waitForState();
    bool submit(NpScene&,SceneArticulationRead&,SceneShapes&,const PxVulkanArticulationCompute*);
    bool enqueue(NpScene&,SceneArticulationRead&,SceneShapes&,const PxVulkanArticulationCompute&);
};
} }
