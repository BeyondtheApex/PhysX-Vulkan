// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneRead.h"

namespace physx { namespace vk {
class SceneShapes;
struct SceneShapeCache;
class SceneArticulationRead;

class SceneArticulationUpdate final : public SceneReadPass, public PxUserAllocated
{
    friend class SceneArticulationWrite;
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
    bool record(NpScene&,SceneArticulationRead&,SceneShapes&,const PxVulkanArticulationCompute*,bool,Params* queued=nullptr);
    bool init();
    bool pack(const SceneArticulationRead&,SceneShapes&,const Params&,bool queued);
    void publish(NpScene&,SceneArticulationRead&,const Params&,const SceneShapeCache* snapshot=nullptr);
public:
    explicit SceneArticulationUpdate(Context& ctx) : SceneReadPass(ctx) {}
    ~SceneArticulationUpdate();
    bool waitForState();
    void retireAll();
    bool submit(NpScene&,SceneArticulationRead&,SceneShapes&,const PxVulkanArticulationCompute*);
    bool enqueue(NpScene&,SceneArticulationRead&,SceneShapes&,const PxVulkanArticulationCompute&);
};
} }
