// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Context.h"
#include "foundation/PxBounds3.h"

namespace physx {
class NpDeformableSurface;
namespace Sc { class Scene; }
namespace vk {
class SurfaceElement;
class SurfaceActor
{
    PX_NOCOPY(SurfaceActor)
public:
    Context& ctx;
    Buffer fields[3];
    PxBounds3 bounds=PxBounds3::empty();
    PxU32 vertices=0,initialized=0;
    SurfaceElement* element=nullptr;
    bool wakeDirty=true;
    enum Transition { None, Wake, Sleep };
    Transition pending=None,completed=None;
    bool join(Sc::Scene&,NpDeformableSurface&);
    void leave();
    void setWake(float counter);
    void endSimulation();
    bool sleeping() const;
    explicit SurfaceActor(Context& context):ctx(context){ ctx.acquireReference(); }
    ~SurfaceActor(){ detach(); ctx.release(); }
    bool attach(PxU32 n);
    void detach();
    bool transfer(VkCommandBuffer,const Buffer& packed,PxU32 mask,bool gather) const;
};
} }
