// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneRead.h"

namespace physx { namespace vk {
class SceneArticulationRead;
class SceneShapes;

class SceneArticulationWrite final : public SceneReadPass
{
    struct Params
    {
        PxU32 type,capacity,stride,indices;
        PxU32 input,status,span,nested;
        PxU32 width,items,stage;
    };
    bool init();
    SceneArticulationRead* deferred=nullptr;
    struct Propagation;
    Propagation* propagation=nullptr;
    bool retirePropagation();
    PxU32 capacity=0,dirty=0;
    bool prepare(const SceneArticulationRead&,const Params&,bool asynchronous);
    void publish(SceneArticulationRead&,const Params&,PxReal wake);
public:
    explicit SceneArticulationWrite(Context& ctx) : SceneReadPass(ctx) {}
    ~SceneArticulationWrite();
    VkResult pollRetirement() const;
    void invalidate(PxU32 id);
    void abandon();
    bool propagate(NpScene&,SceneArticulationRead&,SceneShapes&,const PxVulkanArticulationCompute&);
    bool wait();
    bool submit(SceneArticulationRead&,const PxVulkanArticulationWrite&,PxReal wake,bool asynchronous);
};
} }
