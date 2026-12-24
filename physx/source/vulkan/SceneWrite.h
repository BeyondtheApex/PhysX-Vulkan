// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "PxVulkanDirectGPUAPI.h"

namespace physx {
class NpScene;
namespace vk {
class SceneBodies;
class SceneShapes;

class SceneWrite final : public ComputePass
{
    struct Params
    {
        PxU32 nodes,count,indices,base;
        PxU32 offsets[5],status,rowSize,stage,stride,deviceMotion;
    };
    Buffer packet,provisional,dummy;
    VkDescriptorSet commitSet=VK_NULL_HANDLE;
    bool init();
    bool prepare(NpScene&,SceneBodies&,SceneShapes&,const Params&);
    void publish(NpScene&,SceneBodies&,const Params&);
public:
    explicit SceneWrite(Context& context) : ComputePass(context) {}
    ~SceneWrite();
    bool submit(NpScene&,SceneBodies&,SceneShapes&,const PxVulkanRigidWrite&,PxU32 nodes);
};
} }
