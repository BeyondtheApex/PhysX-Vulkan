// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsPrep.h"
#include "TgsFrame.h"

namespace physx { namespace vk {
struct ArticulationIterations;
class ArticulationInertia;
// Between dynamic averaging and static constraints, before propagation.
// finish runs before the sparse scene commit so coupled solver faults can veto it.
struct IslandIterations
{
    virtual void beforeInternal()=0;
    virtual bool iterate(PxU32 index)=0;
    virtual bool finishIterations()=0;
protected:
    ~IslandIterations()=default;
};
class TgsBodies final : public ComputePass
{
    friend class ArticulationInertia;
    friend class ParticleIsland;
    friend class VolumeIsland;
    struct IslandBuffers
    {
        Buffer scene,frames,bodies,velocities,status;
        PxU32 capacity;
        float dt;
    } island={};
    TgsAverage average;
    ComputePass merge;
    VkDescriptorSet rotationSet=VK_NULL_HANDLE;
    ArticulationInertia* coupled=nullptr;
    PxU64 routeGeneration=0;
    struct MergeParams
    {
        PxU32 total,start,slabs,headers,averageBase,ring,phase,partition;
        PxU32 rigidFirst,rigidCount,extFirst,extCount,rowSize;
    } mp={};
    enum MergeStage { Reset,Claim,Remap,Publish,Sync,Rotations };
    void mergeStage(MergeStage phase,PxU32 count);
    void mergeRoutes();
    void solveRigidPartition(PxU32 partition);
    PxU32 rigidPartitions() const { return hasContacts?contacts.partitions:0; }
    TgsContacts contacts;
    TgsRouting routing;
    TgsPrep prep;
    TgsFrame frame;
    bool hasFrame = false;
    bool frictionEveryIteration = false;
    bool hasPrep = false;
    bool hasContacts = false;
    struct Params
    {
        PxU32 total, start, slabs, outputBase;
        PxU32 averageBase, op, rowSize;
        float invDt;
        TgsVector gravityDt;
        PxU32 ringSize,jointBase,pgs;
    } params = {};
    enum Stage { Validate, Initialize, Accelerate, Integrate, Scatter, WriteBack, ClaimInputs, CheckOutputs, AccelerateGlobal };
    void dispatch(Stage stage);
public:
    explicit TgsBodies(Context& context) : ComputePass(context), average(context), merge(context), contacts(context), routing(context), prep(context), frame(context) {}
    bool init();
    // Record into cmd after begin() and uploads. Bindings and references are
    // immutable for this submission. status[0] must be zero before committing
    // results (1 bad offset, 2 duplicate input, 4 invalid patch, 8 conflicting
    // output, 16 overlapping rows, 32 missing or misrouted velocity, 64 invalid
    // manifold/point range, 128 bad cache, 256 bad report offset, 512 duplicate
    // report, 1024 invalid or duplicate entry, 2048 body conflict within a
    // partition, 4096 insufficient row capacity, 8192 invalid static contact,
    // 16384 invalid or duplicate node, 32768 invalid rigid body input,
    // 65536 failed generation or stale/incompatible primitive, mesh or SDF manager,
    // 131072 invalid or unexpected joint lane, 262144 invalid raw joint input,
    // 524288 mixed routing or articulation failure).
    // Bits 24-28 propagate DirectRigid validation errors when chained.
    // FrameStream also treats the solver bodies, generated prep frames and
    // node-to-solver map as scratch. Scene body state commits in finishFrame.
    // Generated references, headers and current cache
    // are scratch until status is checked. Previous cache is always read-only.
    static PxU64 primitiveWords(const PrepStream* raw)
    {
        return (raw && raw->primitives ? (PxU64(raw->primitives->managers)+31)/32 : 0)+
               (raw && raw->sdf ? (PxU64(raw->sdf->patches)+31)/32 : 0);
    }
    static VkDeviceSize statusBytes(const AverageParams& p, const ContactStream* stream=NULL,const PrepStream* raw=NULL)
    {
        if(!stream) return (1+p.averageBase/96)*sizeof(PxU32);
        // One immutable frame validation result precedes the report claims.
        const PxU64 claims = raw ? 1+(PxU64(raw->forceCount)+raw->reportCount+31)/32 : 0;
        const PxU64 routingBytes = raw && raw->plan ? 4+stream->patches(p)*12+raw->plan->tableBytes() : 0;
        return (stream->reportBase(p)+PxU64(stream->reportJoints)*8+primitiveWords(raw)+claims)*sizeof(PxU32)+routingBytes;
    }
    // Only for compact streams. Returns the byte offset of a uint32 GPU
    // result, the exact row requirement (UINT32_MAX if unrepresentable).
    static VkDeviceSize rowCountOffset(const AverageParams& p, const ContactStream& stream,const PrepStream& raw)
    {
        PX_ASSERT(raw.plan);
        return statusBytes(p,&stream,&raw)-raw.plan->tableBytes()-stream.patches(p)*12-4;
    }
    // Mixed routing borrows one status word per rigid slab, including
    // frames where only the extended stream has dynamic contacts.
    static VkDeviceSize mixedBytes(const AverageParams& p)
    {
        return (1+p.averageBase/3+PxU64(p.bodies)*p.slabs)*sizeof(PxU32);
    }
    bool initialize(const AverageParams& p, const Buffer& velocities, const Buffer& refs, const Buffer& active,
                    const Buffer& bodies, const Buffer& status, TgsVector gravityStepDt, float invDt,
                    const ContactStream* stream=NULL, const PrepStream* raw=NULL,const FrameStream* input=NULL,
                    ArticulationInertia* shared=nullptr,bool gatherLinks=false);
    // Record after publishing link velocities. Both streams contribute to
    // one active mask and one average. Static rigid jobs execute last.
    bool solveMixedContacts(float elapsed,bool velocityIteration,bool friction,bool deferStatic=false);
    void markContacts(float elapsed, float minPen) { if(hasContacts) contacts.mark(cmd,elapsed,minPen); }
    void solveContacts() { if(hasContacts) contacts.solve(cmd); }
    void writeContactReports()
    {
        if(hasContacts) contacts.reports(cmd);
        if(hasPrep)
        {
            prep.dispatch(cmd,TgsPrep::Reports);
            if(prep.mesh.count) prep.dispatchSdf(cmd,TgsPrep::WriteSdf);
        }
    }
    void finishFrame() { if(hasFrame) frame.integrate(cmd); }
    // Complete rigid contact iteration loop after initialize(). With substep
    // forces disabled, frame.gather integrates external forces. Without a
    // FrameStream, the incoming velocities must already include frame forces.
    bool solveContactIsland(PxU32 positionIterations, PxU32 velocityIterations, bool substepForces,
                            const ArticulationIterations* articulations=nullptr,IslandIterations* particles=nullptr,
                            bool sceneClearedMask=false);
    void accelerate() { dispatch(Accelerate); }
    void reduce(bool deferStatic=false);
    void propagate(bool velocityIteration);
    void writeBack() { dispatch(WriteBack); if(hasContacts && !params.pgs) contacts.conclude(cmd); }
};
} }
