// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceTopology.h"
#include "SurfaceSelf.h"
#include "SurfaceShell.h"
#include "SurfaceMembrane.h"
#include "SurfaceMotion.h"
#include "SurfacePins.h"
#include "SurfaceDamping.h"

namespace physx { namespace vk {
class VolumeIsland;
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
    SurfaceSelf collision;
    SurfacePins pins;
    SurfaceMotion motion;
    SurfaceDamping damping;
    SurfaceMembrane membrane;
    SurfaceShell shared,bending;
    Constraints single,combined,extra;
    Buffer model,upload,delta;
    PxU32 vertices=0,triangles=0,pairs=0;
public:
    explicit SurfaceSimulation(Context& c):ctx(c),collision(c),pins(c),motion(c),damping(c),membrane(c),shared(c),bending(c),
                                            single(c),combined(c),extra(c) {}
    ~SurfaceSimulation();
    bool build(VkCommandBuffer,PxU32,const SurfaceTopology&,PxU32 capacity,Buffer& status);
    void complete();
    bool refreshMaterials(VkCommandBuffer,const PxArray<PxU16>& slots,const PxArray<SurfaceMaterial>& materials);
    SurfaceMotion& integrator() { return motion; }
    bool capture(NpScene& scene,SceneSurfaces& owner,NpDeformableSurface& actor,const PxArray<float>& contact,const PxArray<SurfaceMaterial>& materials)
    {
        return pins.capture(scene,owner,actor,contact,materials);
    }
    bool filters(NpDeformableSurface& actor,PxU64 revision,bool& reset)
    {
        const SurfaceSelf::Body body={&actor,0,0,revision};
        return collision.filters(&body,1,reset);
    }
    void publish() { pins.publish(); collision.publish(); }
    void countPins(VkCommandBuffer cmd) { pins.count(cmd); }
    bool solvePins(VkCommandBuffer cmd) { return pins.attach(cmd); }
    void applyPins(VkCommandBuffer cmd) { pins.apply(cmd); }
    void copyPeak(VkCommandBuffer cmd,VkBuffer report,VkDeviceSize offset) const
    {
        collision.copyPeak(cmd,report,offset);
    }
    VkBuffer rigidCounts() const { return pins.rigidCounts(); }
    bool begin(NpDeformableSurface&,VkCommandBuffer,const SurfaceTime&,PxU32 iterations,PxU32 updates,float filter,Buffer&,Buffer&,VolumeIsland* island=nullptr);
    bool energy();
    bool dampStep() { return damping.plane() && damping.bend() && damping.apply(); }
    bool iterate(VkCommandBuffer,const SurfaceTime&,PxU32 iterations,PxU32 updates,
                 PxU32 substeps,Buffer& status,PxU32 i,VolumeIsland* island);
};
} }
