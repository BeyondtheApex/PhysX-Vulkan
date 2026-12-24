// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ArticulationData.h"
#include "TgsPrep.h"

namespace physx { namespace vk {
class TgsBodies;
class ArticulationInertia final : public ComputePass
{
    friend class TgsBodies;
    friend class ParticleIsland;
    friend class VolumeIsland;
    struct Params
    {
        articulation::Vec gravityDt;
        PxU32 trees,links,dofs,substeps;
        PxU32 phase,rowSize,local,pairs,pathCapacity;
        float stepDt;
        PxU32 tgs,setup;
        float elapsed,bias,invDt;
        PxU32 flags,mimics,tendons,attachments,slabs;
        PxU32 bodies,patches,points;
        float bounce,contactBias;
        PxU32 firstPatch,patchCount,groups;
    } p={};
    ComputePass propagation,response,acceleration,selfResponse,joints,solver,velocity,step,frame,publish,advance,mimic,tendon,external,contactPrep,contactSolve,staticSolver,selfSolver;
    PxU32 staticCount=0,selfCount=0,dynamicCount=0;
    ContactGather gather;
    ComputePass frictionPass,linkD6;
    PxU32 linkJobs=0,linkRows=0;
    float jointBias=0,lengthScale=0;
    struct D6Params { PxU32 count,jobs,rows,bodies,links,width,patches; } d6p={};
    struct FrictionParams
    {
        PxU32 bodies,links,patches,points;
        PxU32 indices,indexBase,previousBase,previousCount;
        PxU32 currentBase,forceCount,reportCount,reportBase;
        PxU32 claimBase,headers,stage,rowSize;
        float offset,correlation;
    } fp={};
    bool hasHistory=false;
    void dispatchFriction(VkCommandBuffer target,PxU32 stage);
    bool fixedPointSlots=false,hasReports=false;
    ComputePass rigid;
    TgsAverage rigidAverage;
    struct RigidParams
    {
        PxU32 bodies,start,groups,patches,headers,routes,averageBase,outputBase;
        PxU32 first,count,stage,rowSize,ring,tgs;
    } rp={};
    PxArray<PxU32> ends;
    enum RigidStage { Clear,Link,Close,Snapshot,Scatter,Gather,Forward,GatherShared,ForwardShared };
    bool sharedPool=false,generateSlots=false;
    PxU64 routeGeneration=0;
    Buffer sharedScratch,sharedRefs;
    VkBuffer sharedHandles[15]={};
    void recordRigid(VkCommandBuffer target,RigidStage stage,PxU32 first,PxU32 count);
    bool recordPool(VkCommandBuffer target,float elapsed,bool velocityPass,bool friction,bool route,bool coupled,TgsBodies* scene=nullptr);
    bool solvePartition(VkCommandBuffer target,PxU32 first,PxU32 count,float elapsed,
                        bool velocityPass,bool friction,bool route,bool packed);
    bool routesPrepared=false,hasState=false,hasContactWork=false,velocityPublished=false;
    VkDescriptorSet activitySet=VK_NULL_HANDLE;
    VkBuffer output=VK_NULL_HANDLE;
    void recordPreparation(VkCommandBuffer target,bool continuing);
    bool recordSolver(VkCommandBuffer target,ComputePass& stage,PxU32 phase,PxU32 flags);
public:
    // A compact stream of extended patches in solve order. The prefix
    // of the velocity pool holds two 32-lane endpoints per batch, followed
    // by the standard TgsAverage slots and three accumulated body planes.
    struct RigidPool
    {
        const Buffer& velocities;
        const Buffer& references;
        AverageParams layout;
        const PxU32* ends; // exclusive patch counts, copied at prepare
        PxU32 partitions;
        PxU32 ring=1; // 32 / gpuMaxNumPartitions for incremental remapping
        // Use the rigid solver's velocity pool and active mask. The refs
        // buffer stays independent of the ordinary rigid scatter table.
        bool mixed=false;
        // The external impulse pool is frame-local scratch in this mode.
        // record() starts a new batch and initializes all ranges, slab
        // payloads and tasks. recordNextFrame() requires a drained pool.
        bool generateSlots=false;
    };
    // Previous and current TgsFrictionCache arrays cannot overlap.
    // A scalar force plane and 13 words per friction report follow both.
    // Append the padded uint32 history index table after optional origins
    // in the contact input. Indices are relative to the previous span.
    struct ContactHistory
    {
        const Buffer& cache;
        PxU32 indices,previousBase,previousCount,currentBase;
        PxU32 forceCount,reportCount;
        float offset,correlation;
        // Ordinary rigid patches may follow this span in the scene cache.
        PxU32 trailingPatches=0;
        PxU64 indexBytes() const { return 16*((PxU64(indices)+3)/4); }
        PxU64 claimBytes() const { return 16*((PxU64(forceCount)+reportCount+127)/128); }
        PxU64 reportOffset(PxU32 patches) const
        {
            const PxU64 old=previousCount?PxU64(previousBase)+previousCount:0;
            return PxMax(old,PxU64(currentBase)+patches+trailingPatches)*sizeof(TgsFrictionCache);
        }
        PxU64 bytes(PxU32 patches) const
        {
            return reportOffset(patches)+16*((PxU64(forceCount)+13ull*reportCount+3)/4);
        }
    };
    struct ContactSetup
    {
        const Buffer& input;
        PxU32 bodies,patches,points;
        float bounce,bias;
        const Buffer* work=nullptr;
        // Physical solver slabs, independent of the storage slots in
        // externalImpulses. The bit mask may be shared with TgsContacts.
        const Buffer* active=nullptr;
        PxU32 groups=0;
        const RigidPool* pool=nullptr;
        // Last staticCount patches sorted by absolute link index.
        // Each pairs one link with the world or a prescribed body.
        PxU32 staticCount=0;
        // Immediately before the static suffix, grouped by tree.
        // Preserve insertion order because each contact sees the
        // deferred impulses from earlier contacts of the same tree.
        PxU32 selfCount=0;
        // Zero selects a contiguous point stream. Otherwise each
        // manifold owns exactly pointStride slots, of which only count
        // are initialized. Unused positions never enter the solver.
        PxU32 pointStride=0;
        // Mutable input. Append LinkContactOrigin[patches] after the
        // friction caches and reserve reports->claimBytes() after scratch.
        // Each new preparation refreshes geometry from the GPU reports.
        const LinkContactReports* reports=nullptr;
        // Generate anchors into the input cache area. Reserve an
        // additional history->claimBytes() before any report claims.
        const ContactHistory* history=nullptr;
        const JointStream* joints=nullptr;
    };
    struct JointSetup
    {
        const Buffer& input;
        float stepDt;
        bool tgs;
        bool solve=false;
        bool integrate=false;
        const Buffer* state=nullptr; // optional double-buffered frame output
        PxU32 mimics=0; // optional MimicRange and Mimic tables after Control[]
        PxU32 tendons=0,attachments=0;
        const Buffer* externalImpulses=nullptr; // ImpulseRange[trees] then ImpulseSlab[slabs]
        PxU32 slabs=0;
        const ContactSetup* contacts=nullptr;
    };
    explicit ArticulationInertia(Context& owner): ComputePass(owner),propagation(owner),response(owner),acceleration(owner),selfResponse(owner),joints(owner),solver(owner),velocity(owner),step(owner),frame(owner),publish(owner),advance(owner),mimic(owner),tendon(owner),external(owner),contactPrep(owner),contactSolve(owner),staticSolver(owner),selfSolver(owner),gather(owner),frictionPass(owner),linkD6(owner),rigid(owner),rigidAverage(owner) {}
    bool init();
    // Scratch layout. Check status before consuming COM or link results. Bindings must
    // remain unchanged until all recorded commands complete.
    // status (16 bytes), tree centers, inertia, then in local mode per-link
    // Motion and per-DOF world columns. World mode skips forward propagation.
    // Subtree[links], Projection[dofs], inverse root Blocks[trees],
    // then Acceleration[links] and joint (acceleration, speed, unconstrained speed, saved PGS speed or TGS coordinate).
    // Response[links] follows the joint state. Optional SelfDelta[pairs]
    // follows Response, then optional JointRow[dofs] for internal constraints.
    // Optional solver storage follows: SolverLink[links], Vec[dofs] of
    // accumulated impulses, SolverFeedback[links], then four Vec[links]
    // planes. The first two hold linear and angular output velocities.
    // The last two store TGS linear and angular displacement on output,
    // or PGS position-iteration velocities after recordSaveVelocity.
    // Optional StepState[links] stores accumulated poses and deltas.
    // Tree[trees] and five Vec per link for DFS follow.
    // The next pathCapacity Vec entries are shared
    // by ordered, disjoint [pathBegin,pathBegin+pathCount) slices. Reserve
    // one entry per edge between endpoints, across both branches.
    // The stack is transient and its unused entries are unspecified.
    // One Vec per mimic joint follows the path stack (DOFs and response).
    // Eight Vec per attachment or tendon joint hold length, leaf order, rows, springs and impulses.
    static PxU64 bytes(PxU32 trees,PxU32 links,PxU32 dofs,bool local,PxU32 pairs=0,PxU32 pathCapacity=0,bool setup=false,bool solve=false,bool integrate=false,PxU32 mimics=0,PxU32 attachments=0)
    {
        const PxU64 base=(1+PxU64(trees))*sizeof(articulation::Vec)+PxU64(links)*sizeof(articulation::Inertia)
              +(local?PxU64(links)*sizeof(articulation::Motion)+PxU64(dofs)*sizeof(articulation::WorldColumn):0)
              +PxU64(links)*sizeof(articulation::Subtree)+PxU64(dofs)*sizeof(articulation::Projection)
              +PxU64(trees)*sizeof(articulation::Blocks)+PxU64(links)*sizeof(articulation::Acceleration)
              +PxU64(dofs)*sizeof(articulation::Vec)+PxU64(links)*sizeof(articulation::Response);
        return base+(integrate?PxU64(links)*sizeof(articulation::StepState):0)+PxU64(pairs)*sizeof(articulation::SelfDelta)+((setup||solve)?PxU64(dofs)*sizeof(articulation::JointRow):0)
              +(solve?PxU64(links)*sizeof(articulation::SolverLink)+
                      PxU64(links)*sizeof(articulation::SolverFeedback)+
                      (PxU64(trees)+dofs+9*PxU64(links))*sizeof(articulation::Vec):0)
              +(PxU64(pathCapacity)+mimics+8*PxU64(attachments))*sizeof(articulation::Vec);
    }
    static PxU64 contactInputBytes(PxU32 links,PxU32 bodies,PxU32 patches,PxU32 points)
    {
        return PxU64(bodies)*sizeof(TgsPrepBody)+PxU64(links)*sizeof(articulation::LinkContact)+
               PxU64(patches)*(sizeof(TgsManifold)+sizeof(TgsFrictionCache))+PxU64(points)*sizeof(TgsPoint);
    }
    static PxU64 contactBytes(PxU32 patches,PxU32 points,PxU32 indexedLinks=0,PxU32 indexedTrees=0,PxU32 jointRows=0)
    {
        return (PxU64(indexedLinks)+indexedTrees+11ull*jointRows)*sizeof(articulation::Vec)+PxU64(patches)*sizeof(articulation::ContactPatch)+
               (PxU64(points)+4*PxU64(patches))*sizeof(articulation::ContactRow);
    }
    static PxU64 contactActiveBytes(PxU32 bodies,PxU32 trees,PxU32 groups)
    {
        return (PxU64(bodies)+trees)*((PxU64(groups)+31)/32)*sizeof(PxU32);
    }
    static PxU64 contactWorkBytes(PxU32 bodies,PxU32 patches,PxU32 slabs,PxU32 countedTrees=0,bool packed=false)
    {
        return PxU64(bodies)*sizeof(articulation::ContactRigid)+
               PxU64(patches)*(sizeof(articulation::ContactTask)+sizeof(articulation::ContactResult))+
               (PxU64(slabs)+(packed?patches:0)+(countedTrees?PxU64(bodies)+countedTrees:0))*sizeof(articulation::Vec);
    }
    static PxU64 inputBytes(PxU32 trees,PxU32 links,PxU32 dofs,PxU32 mimics,PxU32 tendons=0,PxU32 attachments=0)
    {
        return PxU64(links)*sizeof(articulation::Frame)+PxU64(dofs)*sizeof(articulation::Control)+
               (mimics?PxU64(trees)*sizeof(articulation::MimicRange)+PxU64(mimics)*sizeof(articulation::Mimic):0)+
               (tendons?PxU64(trees)*sizeof(articulation::TendonRange)+PxU64(tendons)*sizeof(articulation::Tendon)+
                        PxU64(attachments)*sizeof(articulation::Attachment):0);
    }
    bool prepare(PxU32 trees,PxU32 links,PxU32 dofs,articulation::Vec gravityDt,bool substeps,bool local,
                 const Buffer& ranges,const Buffer& input,const Buffer& motion,const Buffer& scratch,
                 const Buffer* requests=NULL,PxU32 pairs=0,PxU32 pathCapacity=0,const JointSetup* setup=NULL);
    // Scene inputs supply axis indices and child frames instead of precomputed
    // columns. Requires host-validated, disjoint DOF ranges and writable motion.
    bool recordScene(VkCommandBuffer target);
    void record(VkCommandBuffer target);
    // Explicit in-place continuation after recordPublish. Requires writable,
    // exclusively owned link, motion and joint input buffers and unchanged
    // configuration. Preserves the batch error until a fresh record().
    // Does not select active islands or apply external edits to the scene.
    // Use the opposite input bank on the following recordPublish.
    bool recordNextFrame(VkCommandBuffer target);
    // After record(), issue one pass per solver phase. This keeps contact
    // coupling and integration points explicit to the caller.
    bool recordIteration(VkCommandBuffer target,const articulation::Iteration& iteration,bool friction=true);
    // Run after publishing motion, once per solver iteration, before
    // partition solves. If clear is false, preserve contributions from
    // other constraints (for example rigid contacts) in the active mask.
    bool recordContactReferences(VkCommandBuffer target,float elapsed,bool velocityPass,bool clear);
    // Run every partition from the prepared pool, then average the rigid
    // endpoints. Tree impulses, when routed, remain pending for the caller.
    bool recordRigidContacts(VkCommandBuffer target,float elapsed,bool velocityPass,bool friction,bool route);
    // Coupled sweep owns the complete external slab pool. Start with empty
    // slots and published velocities. Resolve dependencies at each partition
    // and leave final tree impulses deferred for the internal solver or flush.
    bool recordCoupledContacts(VkCommandBuffer target,float elapsed,bool velocityPass,bool friction);
    // Solve one contiguous partition of extended contacts, retaining the
    // applied forces for subsequent iterations. Publish velocities first.
    // When route is set, link impulses also populate the bound external
    // slabs. Follow with recordPartitionVelocities or recordExternalImpulses.
    bool recordContactIteration(VkCommandBuffer target,PxU32 first,PxU32 count,float elapsed,
                                bool velocityPass,bool friction,bool route);
    // With per-substep forces, record once before each TGS position
    // iteration, including when that iteration has two constraint passes.
    bool recordSubstepForces(VkCommandBuffer target);
    // PGS position/velocity boundary. Consume pending impulses and
    // preserve the link and joint speeds used for pose integration.
    bool recordSaveVelocity(VkCommandBuffer target);
    // After the final velocity iteration. Automatic in solveContactIsland.
    bool recordContactReports(VkCommandBuffer target);
    // End a TGS position iteration. Consume pending impulses and advance
    // joint coordinates, poses and accumulated motion by the configured dt.
    bool recordStep(VkCommandBuffer target);
    // Once after PGS save or the last TGS substep and velocity iterations.
    // Replaces joint .x/.w with total acceleration/position and, when
    // using substep forces, isolated Z with its projection up the tree.
    bool recordFinalize(VkCommandBuffer target);
    static PxU64 stateBytes(PxU32 trees,PxU32 links)
    {
        return 2*(PxU64(trees)*sizeof(articulation::TreeSleep)+PxU64(links)*sizeof(articulation::PublishedLink));
    }
    // Read the selected bank and write the other after recordFinalize.
    // Never promote the result if the scratch status is nonzero.
    bool recordPublish(VkCommandBuffer target,bool secondBank,bool disableSleep);
    // Consume pending impulses once, update joint and link speeds in place
    // and export solver planes. Can also be called on a clean tree.
    bool recordOutputVelocity(VkCommandBuffer target);
    // After recordOutputVelocity, preview just the next partition's
    // readers in the two velocity planes. A tree with no readers keeps
    // its pending slots. Finish with recordExternalImpulses before
    // recording internal constraints, substeps or another flush.
    bool recordPartitionVelocities(VkCommandBuffer target);
    // Consume pending solver slabs and propagate their impulses to the
    // root. Does not flush velocities or discard earlier deferred impulses.
    bool recordExternalImpulses(VkCommandBuffer target);
};

// Shared schedule for stand-alone and mixed scenes. The contact pass
// runs between these two calls, using the same command buffer and time.
struct ArticulationIterations
{
    ArticulationInertia* pass;
    float bias;
    bool tgs,substeps,split;

    bool beforeContacts(VkCommandBuffer target,float elapsed,bool velocity) const
    {
        if(substeps && !velocity && !pass->recordSubstepForces(target)) return false;
        return !split || pass->recordIteration(target,{elapsed,bias,articulation::BeforeContacts,velocity});
    }
    bool solveInternal(VkCommandBuffer target,float elapsed,bool velocity,bool friction) const
    {
        const auto order=split?articulation::AfterContacts:articulation::Combined;
        return pass->recordIteration(target,{elapsed,bias,order,velocity},friction);
    }
    // Particle contacts sample the post-constraint velocities, then
    // contribute deferred impulses before the step or velocity save.
    bool advance(VkCommandBuffer target,bool velocity,bool lastPosition) const
    {
        if(velocity) return true;
        if(tgs) return pass->recordStep(target);
        return !lastPosition || pass->recordSaveVelocity(target);
    }
    bool afterContacts(VkCommandBuffer target,float elapsed,bool velocity,bool lastPosition,bool friction=true) const
    {
        return solveInternal(target,elapsed,velocity,friction) && advance(target,velocity,lastPosition);
    }
};
} }
