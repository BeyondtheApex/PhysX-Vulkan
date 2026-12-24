// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Context.h"
#include "foundation/PxBounds3.h"

namespace physx { namespace vk {
class SurfaceActor
{
    PX_NOCOPY(SurfaceActor)
public:
    Context& ctx;
    Buffer fields[3];
    PxBounds3 bounds=PxBounds3::empty();
    PxU32 vertices=0,initialized=0;
    bool asleep=false;
    explicit SurfaceActor(Context& context):ctx(context){ ctx.acquireReference(); }
    ~SurfaceActor(){ detach(); ctx.release(); }
    bool attach(PxU32 n);
    void detach();
    bool transfer(VkCommandBuffer,const Buffer& packed,PxU32 mask,bool gather) const;
};
} }
