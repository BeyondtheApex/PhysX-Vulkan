// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceTopology.h"
#include "SurfaceShell.h"
#include "SurfaceMembrane.h"
#include "SurfaceMotion.h"
#include "SurfaceDamping.h"

namespace physx { namespace vk {
class SurfaceSimulation
{
    PX_NOCOPY(SurfaceSimulation)
    struct Constraints
    {
        SurfacePlan plan;
        PxArray<PxU32> ends;
        Buffer work;
        explicit Constraints(Context& ctx):plan(ctx) {}
        bool build(Context&,VkCommandBuffer,PxU32 n,const SurfaceBatch&);
        bool active() const { return !ends.empty(); }
    };
    Context& ctx;
    SurfaceMotion motion;
    SurfaceDamping damping;
    SurfaceMembrane membrane;
    SurfaceShell shared,bending;
    Constraints single,combined,extra;
    Buffer model,upload,delta;
    PxU32 vertices=0,triangles=0,pairs=0;
public:
    explicit SurfaceSimulation(Context& c):ctx(c),motion(c),damping(c),membrane(c),shared(c),bending(c),
                                            single(c),combined(c),extra(c) {}
    ~SurfaceSimulation();
    bool build(VkCommandBuffer,PxU32,const SurfaceTopology&);
    void complete();
    bool record(VkCommandBuffer,const SurfaceTime&,PxU32 iterations,PxU32 updates,Buffer& state,Buffer& status);
};
} }
