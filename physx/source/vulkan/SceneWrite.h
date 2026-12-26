// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneRead.h"
#include "PxVulkanDirectGPUAPI.h"

namespace physx {
class NpScene;
namespace vk {
class SceneBodies;
class SceneShapes;

class SceneWrite final : public SceneRigidPass
{
    struct Params
    {
        PxU32 nodes,count,indices,base;
        PxU32 offsets[5],status,rowSize,stage,stride,deviceMotion;
    };
    struct Poses;
    Poses* poses=nullptr;
    Buffer provisional,dummy;
    PxArray<PxU32> clearMasks;
    VkDescriptorSet commitSet=VK_NULL_HANDLE;
    bool init();
    bool prepare(NpScene&,SceneBodies&,SceneShapes&,const Params&);
    void publish(NpScene&,SceneBodies&,const Params&);
public:
    explicit SceneWrite(Context& context) : SceneRigidPass(context) {}
    ~SceneWrite();
    bool wait();
    void invalidate(PxU32 id);
    void abandon();
    bool submit(NpScene&,SceneBodies&,SceneShapes&,const PxVulkanRigidWrite&,PxU32 nodes,bool asynchronous);
};
} }
