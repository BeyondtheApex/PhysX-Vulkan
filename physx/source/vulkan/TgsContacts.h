// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsAverage.h"
#include "TgsContactData.h"

namespace physx { namespace vk {
struct JointStream
{
    const Buffer &source,&frames;
    PxU32 joints,rows;
    float dt,invStep,lengthScale,bias;
    PxU32 d6=0;
};

struct ContactStream
{
    const Buffer& data;
    PxU32 rows;
    PxU32 partitions;
    const PxU32* ends; // cumulative batch counts, immutable while recording
    // Compact constraints against infinite-mass actors follow dynamic batches.
    // Within each body, joints precede contacts. Each type has its own ordinals.
    // Width is PxSceneDesc::gpuMaxNumStaticPartitions, independent of the
    // dynamic partition limit. Each body owns a contiguous run on the GPU.
    PxU32 staticCount = 0, staticWidth = 0;
    bool joints = false;
    const JointStream* jointInput = NULL;
    // Scene writeback uses one record per joint at the tail of the
    // unordered input. Internal solver tests can inspect headers instead.
    PxU32 reportJoints = 0;
    bool wholeIsland = false;
    PxU64 reportBase(const AverageParams& p) const { return jointBase(p)+(joints ? PxU64(p.bodies)*13+PxU64(p.start)*4 : 0); }
    PxU64 jointBase(const AverageParams& p) const { return staticBase(p)+staticWords(p); }
    PxU64 patches(const AverageParams& p) const { return PxU64(p.averageBase/192)*32+staticCount; }
    PxU64 staticBase(const AverageParams& p) const
    {
        return 1+p.averageBase/3+PxU64(p.bodies)*p.slabs+(PxU64(rows)+31)/32;
    }
    PxU64 staticWords(const AverageParams& p) const
    {
        const PxU32 jobs=staticJobs(p);
        return staticCount ? PxU64(p.bodies)*(joints ? 2 : 1)+(jobs ? PxU64(jobs)*9 : PxU64(staticCount)*8) : 0;
    }
    // A run starting at 'first' maps slab j to body+first/width+j.
    // Advancing by the run length increases first/width by at least
    // floor(length/width). Advancing the body covers the partial slab.
    // Use the direct layout when this upper bound would cost more space.
    PxU32 staticJobs(const AverageParams& p) const
    {
        if(!staticCount || !staticWidth) return 0;
        const PxU64 jobs=PxU64(p.bodies)+(staticCount-1)/staticWidth;
        return jobs*9<PxU64(staticCount)*8 ? PxU32(jobs) : 0;
    }
};

class TgsD6 final : public ComputePass
{
    struct Params
    {
        PxU32 count,jobs,rows,bodies,firstJoint,width;
    } params = {};
public:
    explicit TgsD6(Context& context) : ComputePass(context) {}
    bool prepare(const JointStream& j,const Buffer& status,PxU32 bodies);
    void record(VkCommandBuffer target,PxU32 firstJoint);
};

class TgsContacts final : public ComputePass
{
    // Owner checks storage sizes, clears the status buffer and claims the
    // initial velocities before validation of the partition chain.
    friend class TgsBodies;
    struct Params
    {
        PxU32 start, total, stride, slabs;
        PxU32 batchCount, rows, first, end;
        PxU32 stage, rowSize;
        float elapsed, minPen;
        PxU32 staticCount, staticWidth, staticBase, patches;
        PxU32 jobs,jointBase,routeBase,firstJoint,reportJoints,wholeIsland,pgs,skipFriction,inPlace,fieldPitch;
    } params = {};
    PxU32 partitions = 0;
    const PxU32* ends = NULL;
    ComputePass mixed;
    ComputePass jointPrep;
    TgsD6 d6Prep;
    struct PrepParams
    {
        PxU32 patches,jobs,rows,width;
        float step,invStep,dt,invDt,lengthScale,bias;
        PxU32 stage,bodies,start,pgs;
    } prepParams = {};
    bool prepareJoints(const ContactStream& stream,const Buffer& status,float step,float invDt);
    void generateJoints(VkCommandBuffer target);
    bool joints=false;
    enum Stage { Claim, Check, Mark, Solve, ClaimStatic, SolveStatic, MergeStatic, Conclude, Reports };
    void dispatch(VkCommandBuffer target, Stage stage, PxU32 first, PxU32 end);
    explicit TgsContacts(Context& context) : ComputePass(context),mixed(context),jointPrep(context),d6Prep(context) {}
    bool init();
    bool prepare(const AverageParams& p, const ContactStream& stream, const Buffer& velocities,
                 const Buffer& active, const Buffer& status);
    void conclude(VkCommandBuffer target) { if(joints) dispatch(target,Conclude,0,params.patches); }
    void reports(VkCommandBuffer target) { if(joints) dispatch(target,Reports,0,params.patches); }
    void validate(VkCommandBuffer target);
    void mark(VkCommandBuffer target, float elapsed, float minPen);
    void solve(VkCommandBuffer target);
    void solveStatic(VkCommandBuffer target);
};
} }
