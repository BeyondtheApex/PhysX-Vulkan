// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneRead.h"

namespace physx { namespace vk {
class SceneArticulationRead;

class SceneArticulationWrite final : public SceneReadPass
{
    struct Params
    {
        PxU32 type,capacity,stride,indices;
        PxU32 input,status,span,nested;
        PxU32 width,items,stage;
    };
    bool init();
    bool prepare(const SceneArticulationRead&,const Params&,bool asynchronous);
    void publish(SceneArticulationRead&,const Params&,PxReal wake);
public:
    explicit SceneArticulationWrite(Context& ctx) : SceneReadPass(ctx) {}
    bool submit(SceneArticulationRead&,const PxVulkanArticulationWrite&,PxReal wake,bool asynchronous);
};
} }
