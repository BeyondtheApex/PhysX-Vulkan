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

// Ordered tetrahedral partitions. Each tetrahedron produces four slots.
// A slot feeds either one later partition or a vertex's final copy range.
// All offsets are in uint4 rows, except for the packed vertex prefix sums.
struct VolumeSchedule
{
    PxU32 copies,ends[8]; // cumulative element counts for the ordered partitions
    PxU32 arity=1; // tetrahedra per element, 1 for direct mesh, 5 or 6 for voxels
    // Voxels have no copy ranges. Entries after ends[7] form the Jacobi
    // partition. After the body quaternions, store per cell a uint4
    // (first tet, flipped, 0, 0), eight local vertex IDs, one material,
    // and three inverse rest columns for each constituent tet.
    // Append initial quaternion per body, then six rows per scheduled tet
    // [tet ID, forwarded-corner mask, 0, 0], uint4 output slots, three
    // inverse rest columns, [Young, Poisson, damping, model], then one
    // cumulative uint copy count per simulation vertex.
    PxU64 inputBytes(VolumeLayout l) const
    {
        if(arity>1) return l.inputBytes()+16*(l.bodies+4ull*(l.tets/arity)+3ull*l.tets);
        return l.inputBytes()+16*(l.bodies+6ull*l.tets+(PxU64(l.vertices)+3)/4);
    }
    // Append the persistent simulation rotation of each tetrahedron.
    PxU64 stateBytes(VolumeLayout l) const { return l.stateBytes()+16ull*l.tets; }
    // Two float4 rows per slot, used first for validation then for x,v.
    PxU64 workBytes(VolumeLayout l) const
    {
        if(arity>1) return l.workBytes()+16ull*(l.vertices+PxU64(l.bodies));
        return l.workBytes()+32*(4ull*l.tets+copies);
    }
};

struct VolumeTime
{
    float gx,gy,gz,dt;
    float velocityScale,wakeReset;
    PxU32 positionIterations; // zero for PGS, otherwise the TGS substep count
    bool forcesEachStep;
};

// One descriptor set per pipeline and active batch. Do not prepare another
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
        float gx,gy,gz,dt,step,invDt,velocityScale,wakeReset,invStep;
    } p={};
    static_assert(sizeof(Push)==68,"FEM push layout");
    PxU32 remaining=0;
    ComputePass elastic;
    struct ElasticPush
    {
        VolumeLayout l;
        VolumeSchedule schedule;
        PxU32 phase,row,start,count,first,tgs;
        float invStep;
    } ep={};
    static_assert(sizeof(ElasticPush)==88,"Volume elastic layout");
    void elasticDispatch(PxU32 stage,PxU32 count,PxU32 start,bool beginPipeline=true);
    bool ready=false,scheduled=false,advanced=false;
    VkCommandBuffer target=VK_NULL_HANDLE;
    void dispatch(Stage stage,PxU32 count,bool beginPipeline=true);
    static bool motionWave(VolumeMotion* const* passes,PxU32 count,Stage stage);
public:
    explicit VolumeMotion(Context& context):ComputePass(context),elastic(context) {}
    bool init();
    bool prepare(VkCommandBuffer,const VolumeLayout&,const VolumeTime&,const Buffer& input,
                 const Buffer& current,const Buffer& candidate,const Buffer& work,
                 const VolumeSchedule* schedule=nullptr);
    // TGS position iterations follow step(). Subsequent velocity
    // iterations solve again at the substep dt without advancing time.
    bool solveElastic(bool velocityIteration=false);
    // Exclusive scene frames only. Each pass must own disjoint state,
    // work and input buffers, and record on the same command buffer.
    static bool solveElasticBatch(VolumeMotion* const* passes,PxU32 count,bool velocityIteration);
    static bool stepBatch(VolumeMotion* const* passes,PxU32 count);
    static bool applyExternalBatch(VolumeMotion* const* passes,PxU32 count);
    static bool finalizeBatch(VolumeMotion* const* passes,PxU32 count);
    bool resume(VkCommandBuffer commands,const VolumeTime& time);
    bool step();
    bool applyExternal();
    bool applyDeformation();
    bool embed();
    bool finalize();
    // The last two work rows contain the BV32 root and contact distances.
    bool report(const Buffer& work,const Buffer& candidate,const Buffer& readback);
    bool commit();
};
} }
