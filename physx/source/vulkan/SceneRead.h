// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "PxVulkanDirectGPUAPI.h"

namespace physx {
class NpScene;
namespace vk {
class SceneBodies;

class SceneRead final : public ComputePass
{
    struct Params
    {
        PxU32 nodes,resident,count,indices;
        PxU32 offsets[5],status,rowSize,stage;
    };
    Buffer packet;
    bool reserve(PxU32 required,PxU32 keep);
    bool pending=false;
    bool snapshot(const NpScene&,const SceneBodies&,const Params&,bool reportsReady);
    bool init();
public:
    explicit SceneRead(Context& context) : ComputePass(context) {}
    ~SceneRead();
    bool wait();
    bool submit(const NpScene&,const SceneBodies&,const PxVulkanRigidRead&,bool reportsReady,PxU32 nodes);
};
} }
