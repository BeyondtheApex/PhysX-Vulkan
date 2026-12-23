// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneRead.h"

namespace physx { namespace vk {
class SceneShapes;
class SceneArticulationRead;

class SceneArticulationUpdate final : public SceneReadPass
{
    struct Params
    {
        PxU32 count,capacity,indices,status;
        PxU32 trees,output,input,width;
        PxU32 automatic,stage,operation,destination,results,groups;
    };
    bool init();
    bool pack(const SceneArticulationRead&,SceneShapes&,const Params&);
    void publish(NpScene&,SceneArticulationRead&,const Params&);
public:
    explicit SceneArticulationUpdate(Context& ctx) : SceneReadPass(ctx) {}
    bool submit(NpScene&,SceneArticulationRead&,SceneShapes&,const PxVulkanArticulationCompute*);
};
} }
