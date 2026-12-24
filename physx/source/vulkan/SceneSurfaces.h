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
    Frame* frame=nullptr;
public:
    SceneSurfaces()=default;
    SceneSurfaces(const SceneSurfaces&)=delete;
    SceneSurfaces& operator=(const SceneSurfaces&)=delete;
    ~SceneSurfaces();
    void remove(NpDeformableSurface&);
    bool capture(NpScene&,NpDeformableSurface&,bool tgs,float dt);
    bool active() const { return frame!=nullptr; }
    bool run(PxU32& error);
};
} }
