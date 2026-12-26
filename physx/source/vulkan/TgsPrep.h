// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsRouting.h"
#include "TgsPrepData.h"

namespace physx { namespace vk {
class SDFContacts;
struct SdfLocation;
// A caller with a compact partition plan can reserve a contiguous range
// for an unmodified primitive contact bucket. The manager ID is stored in
// TgsManifold::manager. The point slots per entry must be exclusive.
struct PrimitiveRange
{
    const Buffer& contacts;
    const Buffer& status;
    PxU32 managers,first,count,firstPoint;
    // Set this to use the full change packet as status. Force offsets are
    // then taken from the device's compact point stream plus forceBase.
    bool compactForces=false;
    PxU32 forceBase=0,pointLimit=2;
    // With meshes, contacts holds the compact primitive SDK reports then
    // MeshReport<24 or 28>[meshPairs]. Each mesh owns four consecutive solver IDs.
    // On entry, count and firstPoint give the manager patch and point counts.
    PxU32 meshPairs=0;
    bool paddedMeshes=false;
    // Compact routes normally alias temporary point storage. For a
    // retained Direct table they live after all dynamic source rows.
    bool packedRoutes=false,tailRoutes=false;
};
// An independent range of unmodified mesh/mesh patches. The partition
// may skip managers without response. Never reserve 128 lanes per pair.
struct SdfSolverRange
{
    const SDFContacts& contacts;
    PxU32 patches,points; // published totals including non-solving pairs
    PxU32 first,count,firstPoint,forceBase;
    static void route(TgsManifold&,const SdfLocation&,PxU32 location,PxU32 localPatch);
};
struct PrepStream
{
    // Contiguous arrays of bodies, manifolds (32 per batch), points, then
    // uint32 indices relative to the previous cache span, padded to 16 bytes.
    const Buffer& source;
    const Buffer& cache;
    PxU32 points, indices, previousBase, previousCount, currentBase;
    // After both cache spans, forceCount FP32 impulses followed by
    // reportCount records matching PxgFrictionPatchGPU (13 words each).
    PxU32 forceCount, reportCount;
    float dt, invStep, bounceThreshold, frictionOffset, correlationDistance, bias;
    // With a plan, supply count()+staticCount unordered, unpadded manifolds with
    // partition and entry instead of slab and outA. outB and firstRow are
    // scratch (SdfSolverRange uses them until gather). For static or
    // kinematic B, use partition=UINT32_MAX and
    // entry=the zero-based ordinal for A in SDK solve order, counted
    // independently for static joints and static contacts.
    // The GPU packs actual rows within ContactStream::rows.
    // The references buffer is then GPU scratch/output, never an input.
    const TgsPartitionPlan* plan = NULL;
    const PrimitiveRange* primitives = NULL;
    float ccdMaxSeparation=PX_MAX_F32;
    const SdfSolverRange* sdf=NULL;
};

// One immutable origin after the friction caches per extended patch.
// Body order, solve order and manager identity stay in TgsManifold.
// Preserve metadata overwritten by gather so recording is repeatable.
struct alignas(16) LinkContactOrigin
{
    enum Kind : PxU32 { Provided,Primitive,Sdf };
    PxU32 kind,count,firstPoint,writeback;
    LinkContactOrigin()=default;
    LinkContactOrigin(Kind source,const TgsManifold& m)
        : kind(source),count(m.count),firstPoint(m.firstPoint),writeback(m.writeback) {}
};
static_assert(sizeof(LinkContactOrigin)==16,"Link gather origin ABI");

struct LinkContactReports
{
    // Entries may be interleaved with callback-owned contacts. Each
    // range describes a producer, first and firstPoint must be zero.
    const PrimitiveRange* primitives;
    const SdfSolverRange* sdf;
    PxU32 forceCount;
    PxU64 claimBytes() const
    {
        const PxU64 a=primitives?primitives->managers:0,b=sdf?sdf->patches:0;
        return 4*((a+31)/32+(b+31)/32+2);
    }
};

class ContactGather
{
    friend class TgsPrep;
    friend class TgsBodies;
    friend class ArticulationInertia;
    ComputePass primitive,sdf;
    struct PrimitiveParams
    {
        PxU32 first,count,pointStart,pairs,manifoldBase,entries,frameStatus,rowSize,stage;
        PxU32 compactForces,forceBase,forceCount,pointLimit,meshPairs,reportStride;
        PxU32 sdfFirst,sdfCount,linkStride,origins,packedRoutes;
    } input = {};
    struct SdfParams
    {
        PxU32 first,count,pointStart,managers,manifoldBase,entries,frameStatus,rowSize,stage;
        PxU32 forceBase,patches,points,patchBase,pointBase,forceOffset,cacheBase;
        PxU32 claimBase,primitiveFirst,primitiveCount,linkStride,origins;
    } mesh = {};
    VkBuffer claims=VK_NULL_HANDLE;
    PxU64 claimOffset=0,claimSize=0;
    enum SdfStage { ValidateSdf, GatherSdf, WriteSdf, CheckSdfSpan };
    bool initGather(bool usePrimitives,bool useSdf);
    void gatherPrimitives(VkCommandBuffer target);
    void dispatchPrimitive(VkCommandBuffer target,PxU32 stage);
    void dispatchSdf(VkCommandBuffer target,SdfStage stage);
    bool prepareLinks(const LinkContactReports& reports,const Buffer& source,const Buffer& scratch,
                      PxU32 bodies,PxU32 links,PxU32 patches,PxU32 stride,PxU64 offset,
                      const Buffer* const* bound,PxU32 boundCount,const Buffer* cache,PxU32 reportBase);
    void gatherLinks(VkCommandBuffer target);
public:
    explicit ContactGather(Context& owner):primitive(owner),sdf(owner) {}
};

class TgsPrep final : public ComputePass, private ContactGather
{
    friend class TgsBodies;
    struct Params
    {
        PxU32 bodies, patches, points, indices;
        PxU32 previousBase, previousCount, currentBase, stage;
        float step, invStep, dt, invDt;
        float bounce, offset, correlation, bias;
        PxU32 rowSize;
        PxU32 forceCount, reportCount, reportBase, claimBase;
        PxU32 entries, routeBase, width, pgs;
        float ccdMaxSeparation;
        PxU32 fieldPitch;
    } params = {};
    enum Stage { Headers, Rows, Reports };
    explicit TgsPrep(Context& context) : ComputePass(context),ContactGather(context) {}
    bool init();
    bool prepare(const PrepStream& prep, const ContactStream& stream, const AverageParams& p,
                 const Buffer& status, PxU32 claimBase, PxU32 routeBase, float step, float invDt);
    void dispatch(VkCommandBuffer cmdBuffer, Stage stage);
};
} }
