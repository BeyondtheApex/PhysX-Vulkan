// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"

namespace physx { namespace vk {

struct VolumeLayout
{
    PxU32 bodies,vertices,tets,collision,jacobi;
    struct Body
    {
        // Exclusive prefix sums. Geometry indices below are local to this body.
        PxU32 endVertex,endTet,endCollision,endJacobi;
        PxU32 flags;
        float damping,maxSpeed,jacobiScale;
        float settlingThreshold,sleepThreshold,settlingDamping;
        PxU32 reserved;
    };
    enum Flag : PxU32 { Kinematic=1, Partial=2, Targets=4, NoGravity=8, Speculative=16 };
    // Body[], targets[vertices], uint4 tetrahedra[tets], uint4 remaps
    // (tet index in x) and float4 weights[collision], uint indices[jacobi].
    PxU64 inputBytes() const
    {
        return sizeof(Body)*PxU64(bodies)+16*(PxU64(vertices)+tets+2ull*collision+(PxU64(jacobi)+3)/4);
    }
    // Four-lane rows for position/inverse mass, velocity/inverse mass,
    // collision position/inverse mass and per-body wake/CCD/awake/changed.
    PxU64 stateBytes() const { return 16*(2ull*vertices+collision+bodies); }
    // Status, frame displacements, weighted corrections, uint4 tags
    // (owner, Jacobi member, deformed, cannot deform), two multiplier rows
    // per tet, then a little-endian bit mask of transitions in active order.
    PxU64 workBytes() const { return 16*(1+3ull*vertices+2ull*tets+(PxU64(bodies)+127)/128); }
};
static_assert(sizeof(VolumeLayout::Body)==48,"FEM volume descriptor");

struct VolumeTime
{
    float gx,gy,gz,dt;
    float velocityScale,wakeReset;
    PxU32 positionIterations; // zero for PGS, otherwise the TGS substep count
    bool forcesEachStep;
};

// One descriptor set for the whole active batch. Do not prepare another
// batch on the same instance until the previous submission has finished
// or its command buffer has been discarded. The current state stays
// intact until commit. The solver reads and writes the candidate and work
// streams between these passes. Discard the command buffer on host failure.
class VolumeMotion final : public ComputePass
{
    enum Stage : PxU32 { Headers,Topology,Predict,Step,External,Deformation,Embed,Finalize,Sleep,Commit };
    struct Push
    {
        VolumeLayout layout;
        PxU32 phase,row,flags;
        float gx,gy,gz,dt,step,invDt,velocityScale,wakeReset;
    } p={};
    static_assert(sizeof(Push)==64,"FEM push layout");
    PxU32 remaining=0;
    bool ready=false;
    VkCommandBuffer target=VK_NULL_HANDLE;
    void dispatch(Stage stage,PxU32 count);
public:
    explicit VolumeMotion(Context& context):ComputePass(context) {}
    bool init();
    bool prepare(VkCommandBuffer,const VolumeLayout&,const VolumeTime&,const Buffer& input,
                 const Buffer& current,const Buffer& candidate,const Buffer& work);
    bool step();
    bool applyExternal();
    bool applyDeformation();
    bool embed();
    bool finalize();
    bool commit();
};
} }
