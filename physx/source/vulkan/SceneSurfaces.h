// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "foundation/PxSimpleTypes.h"

namespace physx {
class NpDeformableSurface;
class NpScene;
namespace vk {
class SceneSurfaces
{
    struct Frame;
    struct Group;
    Group* group=nullptr;
    Frame* frame=nullptr;
public:
    static constexpr PxU32 ContactOverflow=0x4000u; // SurfacePins.slang
    SceneSurfaces()=default;
    SceneSurfaces(const SceneSurfaces&)=delete;
    SceneSurfaces& operator=(const SceneSurfaces&)=delete;
    ~SceneSurfaces();
    void remove(NpDeformableSurface&);
    bool capture(NpScene&,NpDeformableSurface&,bool tgs,float dt);
    bool active() const { return frame || group; }
    bool run(PxU32& error);
};
} }
