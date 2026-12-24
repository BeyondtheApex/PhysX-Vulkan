// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "foundation/PxSimpleTypes.h"
#include <vulkan/vulkan.h>

namespace physx {
class NpDeformableSurface;
class NpScene;
namespace vk {
class SceneSDF;
class SceneSurfaces
{
    struct Frame;
    struct Group;
    bool recorded=false;
    Group* group=nullptr;
    Frame* frame=nullptr;
public:
    static constexpr PxU32 ContactOverflow=0x4000u; // SurfacePins.slang
    explicit SceneSurfaces(SceneSDF& fields):atlas(fields) {}
    SceneSDF& atlas;
    bool recordFields(VkCommandBuffer cmd);
    SceneSurfaces(const SceneSurfaces&)=delete;
    SceneSurfaces& operator=(const SceneSurfaces&)=delete;
    ~SceneSurfaces();
    void remove(NpDeformableSurface&);
    bool capture(NpScene&,NpDeformableSurface&,bool tgs,float dt);
    bool active() const { return frame || group; }
    bool run(PxU32& error);
};
} }
