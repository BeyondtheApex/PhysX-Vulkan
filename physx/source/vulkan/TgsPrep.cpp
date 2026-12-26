// SPDX-License-Identifier: Apache-2.0
#include "TgsPrep.h"
#include "PrimitiveData.h"
#include "MeshData.h"
#include "ContactChanges.h"
#include "SDFContacts.h"

namespace physx { namespace vk {
void SdfSolverRange::route(TgsManifold& m,const SdfLocation& loc,PxU32 index,PxU32 localPatch)
{
    // Capture the expected span and identity with the partition. Geometry
    // stays on the GPU. Both unused routing words survive until gather.
    m.manager=index;
    m.outB=loc.manager;
    m.firstRow=localPatch<loc.patches ? loc.patch+localPatch : PX_MAX_U32;
    m.count=loc.patches;
    m.firstPoint=loc.points;
    m.writeback=loc.firstPoint;
}

bool TgsPrep::init()
{
    static_assert(sizeof(Params)==108, "TGS preparation constants");
    static const PxU32 code[] = {
#include "TgsPrep.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4) && initGather(true,true);
}

bool ContactGather::initGather(bool usePrimitives,bool useSdf)
{
    static const PxU32 gatherCode[] = {
#include "TgsPrimitive.inl"
    };
    static const PxU32 sdfCode[] = {
#include "TgsSDF.inl"
    };
    return (!usePrimitives || primitive.pipeline || primitive.create(gatherCode,sizeof(gatherCode),sizeof(PrimitiveParams),4)) &&
           (!useSdf || sdf.pipeline || sdf.create(sdfCode,sizeof(sdfCode),sizeof(SdfParams),4));
}

static bool validPrimitive(const PrimitiveRange& r,PxU32 forceCount)
{
    if(r.meshPairs && (r.meshPairs>r.managers/4 || r.pointLimit!=6 || !r.compactForces ||
                        PxU64(r.forceBase)+6*PxU64(r.managers)>forceCount)) return false;
    const PxU32 primitives=r.managers-4*r.meshPairs;
    const PxU64 inputBytes=r.meshPairs ? ContactChanges::reportBytes(primitives,6)+
        PxU64(r.meshPairs)*meshReportBytes(r.paddedMeshes) : primitiveContactBytes(r.managers,r.pointLimit);
    if(!r.managers || !r.count ||
       (r.pointLimit!=2 && r.pointLimit!=6) || r.status.size<4 ||
       r.contacts.size<inputBytes) return false;
    if(r.compactForces && (r.status.size<ContactChanges::dataBytes(primitives) || r.forceBase>forceCount))
        return false;
    return true;
}
static bool validSdf(Context& ctx,const SdfSolverRange& r,PxU32 forceCount)
{
    const auto& writer=r.contacts;
    if(&writer.ctx!=&ctx || !writer.managers() || !r.count || r.count>r.patches ||
       r.patches>128ull*writer.managers() || r.points<r.patches || r.points>6ull*r.patches ||
       writer.patchOffset()+64ull*r.patches>writer.pointOffset() ||
       writer.pointOffset()+16ull*r.points>writer.forceOffset() ||
       PxU64(r.forceBase)+r.points>forceCount) return false;
    return true;
}

bool ContactGather::prepareLinks(const LinkContactReports& reports,const Buffer& source,const Buffer& scratch,
                                 PxU32 bodies,PxU32 links,PxU32 patches,PxU32 stride,PxU64 offset,
                                 const Buffer* const* bound,PxU32 boundCount,const Buffer* cache,PxU32 reportBase)
{
    const auto* a=reports.primitives;
    const auto* b=reports.sdf;
    const PxU64 total=(a?PxU64(a->count):0)+(b?PxU64(b->count):0);
    if(!stride || !total || total>patches || offset+reports.claimBytes()>scratch.size) return false;
    const auto valid=[&](const Buffer& buffer)
    {
        if(!buffer.handle || buffer.size>primitive.ctx.properties.limits.maxStorageBufferRange) return false;
        for(PxU32 i=0;i<boundCount;++i) if(bound[i] && buffer.handle==bound[i]->handle) return false;
        return true;
    };
    // The source and scratch storage ranges were checked by the solver.
    const PxU32 base=8*bodies+links;
    const PxU32 origins=base+patches*(7+2*stride+10);
    const PxU32 split=PxU32(offset/4)+(a?(a->managers+31)/32:0);
    input={};
    mesh={};
    if(a)
    {
        const PrimitiveRange& r=*a;
        if(r.packedRoutes || r.first || r.firstPoint || !r.count || r.count>r.managers || stride<r.pointLimit ||
           !valid(r.contacts) || !valid(r.status) || r.contacts.handle==r.status.handle ||
           !validPrimitive(r,reports.forceCount)) return false;
        input={0,r.count,0,r.managers,base,patches,split,0,0,
               PxU32(r.compactForces),r.forceBase,reports.forceCount,r.pointLimit,r.meshPairs,meshReportBytes(r.paddedMeshes)/16,
               0,b?b->count:0,stride,origins};
    }
    if(b)
    {
        const SdfSolverRange& r=*b;
        const auto& writer=r.contacts;
        if(r.first || r.firstPoint || stride<6 || !valid(writer.result()) ||
           (a && (a->contacts.handle==writer.result().handle || a->status.handle==writer.result().handle)) ||
           !validSdf(primitive.ctx,r,reports.forceCount)) return false;
        mesh={0,r.count,0,writer.managers(),base,patches,split+1,0,0,
              r.forceBase,r.patches,r.points,PxU32(writer.patchOffset()/4),PxU32(writer.pointOffset()/4),
              PxU32(writer.forceOffset()/4),reportBase*4,split+2,0,a?a->count:0,stride,origins};
    }
    if(!initGather(a!=nullptr,b!=nullptr)) return false;
    if(a)
    {
        const Buffer* src[]={&a->contacts,&a->status,&source,&scratch};
        primitive.updateBindings(src,4);
    }
    if(b)
    {
        // Without a history cache the writeback stage is never dispatched.
        const Buffer* src[]={&b->contacts.result(),&source,cache?cache:&source,&scratch};
        sdf.updateBindings(src,4);
    }
    claims=scratch.handle;
    claimOffset=offset;
    claimSize=reports.claimBytes();
    return true;
}

void ContactGather::gatherLinks(VkCommandBuffer target)
{
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    const auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const auto transfer=VK_PIPELINE_STAGE_TRANSFER_BIT;
    barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(target,compute|transfer,transfer,0,1,&barrier,0,NULL,0,NULL);
    vkCmdFillBuffer(target,claims,claimOffset,claimSize,0);
    barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(target,compute|transfer,compute,0,1,&barrier,0,NULL,0,NULL);
    // Validate all producers before publishing any geometry or offsets.
    if(input.count) dispatchPrimitive(target,0);
    if(mesh.count) dispatchSdf(target,ValidateSdf);
    if(input.count) dispatchPrimitive(target,2);
    if(mesh.count) dispatchSdf(target,CheckSdfSpan);
    if(input.count) dispatchPrimitive(target,1);
    if(mesh.count) dispatchSdf(target,GatherSdf);
}

bool TgsPrep::prepare(const PrepStream& s, const ContactStream& stream, const AverageParams& p,
                      const Buffer& status, PxU32 claimBase, PxU32 routeBase, float step, float invDt)
{
    const PxU64 total = PxU64(p.start)+p.bodies;
    const PxU64 patches = stream.patches(p);
    const PxU32 entries = s.plan ? s.plan->count()+stream.staticCount : PxU32(patches);
    const PxU64 bytes = total*sizeof(TgsPrepBody)+PxU64(entries)*sizeof(TgsManifold)+
        PxU64(s.points)*sizeof(TgsPoint)+((PxU64(s.indices)+3)/4)*16;
    const PxU64 prevEnd = s.previousCount ? PxU64(s.previousBase)+s.previousCount : 0;
    const PxU64 currEnd = PxU64(s.currentBase)+patches;
    const PxU64 reportBase = PxMax(prevEnd,currEnd)*sizeof(TgsFrictionCache)/16;
    const PxU64 reportWords = s.forceCount+PxU64(s.reportCount)*13;
    if(bytes>s.source.size || reportBase+(reportWords+3)/4>s.cache.size/16 ||
       (s.previousCount && (prevEnd>s.cache.size/sizeof(TgsFrictionCache) ||
           (s.currentBase<prevEnd && s.previousBase<currEnd))) ||
       !PxIsFinite(s.dt) || !PxIsFinite(s.invStep) || s.dt<=0 || s.invStep<=0 ||
       !PxIsFinite(s.bounceThreshold) || !PxIsFinite(s.frictionOffset) ||
       !PxIsFinite(s.correlationDistance) || !PxIsFinite(s.bias))
        return false;
    mesh={};
    if(s.sdf)
    {
        const auto& r=*s.sdf;
        const auto& writer=r.contacts;
        if(!s.plan || !validSdf(ctx,r,s.forceCount) || PxU64(r.first)+r.count>entries ||
           PxU64(r.firstPoint)+6ull*r.count>s.points) return false;
        if(s.primitives)
        {
            const auto& a=*s.primitives;
            if((r.first<PxU64(a.first)+a.count && a.first<PxU64(r.first)+r.count) ||
               (r.firstPoint<PxU64(a.firstPoint)+PxU64(a.pointLimit)*a.count &&
                a.firstPoint<PxU64(r.firstPoint)+6ull*r.count)) return false;
        }
        mesh={r.first,r.count,r.firstPoint,writer.managers(),8*PxU32(total),entries,claimBase-1,0,0,
              r.forceBase,r.patches,r.points,PxU32(writer.patchOffset()/4),PxU32(writer.pointOffset()/4),
              PxU32(writer.forceOffset()/4),PxU32(reportBase*4),
              PxU32(stream.reportBase(p)+PxU64(stream.reportJoints)*8),
              s.primitives ? s.primitives->first : 0,s.primitives ? s.primitives->count : 0};
        const Buffer* src[]={&writer.result(),&s.source,&s.cache,&status};
        sdf.updateBindings(src,4);
    }
    if(s.primitives)
    {
        const PrimitiveRange& r=*s.primitives;
        if(!s.plan || !validPrimitive(r,s.forceCount) || PxU64(r.first)+r.count>entries ||
           PxU64(r.firstPoint)+r.pointLimit*PxU64(r.count)>s.points) return false;
        const PxU64 routeByte=r.tailRoutes ? bytes : total*sizeof(TgsPrepBody)+PxU64(entries)*sizeof(TgsManifold);
        if(r.tailRoutes && (!r.packedRoutes || routeByte+48ull*entries>s.source.size)) return false;
        input={r.first,r.count,r.firstPoint,r.managers,8*PxU32(total),entries,claimBase-1,0,0,
               PxU32(r.compactForces),r.forceBase,s.forceCount,r.pointLimit,r.meshPairs,meshReportBytes(r.paddedMeshes)/16,
               mesh.first,mesh.count,0,0,r.packedRoutes ? PxU32(routeByte/16) : 0u};
        if(r.packedRoutes && (r.meshPairs || r.first || r.count!=entries || r.firstPoint ||
           r.pointLimit<2 || !r.compactForces || s.sdf)) return false;
        const Buffer* src[]={&r.contacts,&r.status,&s.source,&status};
        primitive.updateBindings(src,4);
    }
    params = {PxU32(total),PxU32(patches),s.points,s.indices,s.previousBase,s.previousCount,s.currentBase,0,
              step,s.invStep,s.dt,invDt,s.bounceThreshold,s.frictionOffset,s.correlationDistance,s.bias,0,
              s.forceCount,s.reportCount,PxU32(reportBase),claimBase,entries,routeBase,s.plan ? s.plan->maxPartitions() : 0,0,s.ccdMaxSeparation,1};
    const Buffer* buffers[] = {&s.source,&s.cache,&stream.data,&status};
    updateBindings(buffers,4);
    return true;
}

void ContactGather::dispatchSdf(VkCommandBuffer target,SdfStage stage)
{
    const PxU32 groups=((stage==ValidateSdf || mesh.linkStride ? mesh.entries : mesh.count)+127)/128,rows=(groups+65534)/65535;
    const PxU32 width=(groups+rows-1)/rows;
    mesh.rowSize=width*128;
    mesh.stage=stage;
    sdf.bind(target);
    vkCmdPushConstants(target,sdf.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(mesh),&mesh);
    vkCmdDispatch(target,width,rows,1);
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT;
    const auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    vkCmdPipelineBarrier(target,compute,compute|VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&b,0,nullptr,0,nullptr);
}

void ContactGather::gatherPrimitives(VkCommandBuffer target)
{
    dispatchPrimitive(target,0);
    dispatchPrimitive(target,1);
}

void ContactGather::dispatchPrimitive(VkCommandBuffer target,PxU32 stage)
{
    const PxU32 groups=(input.entries+127)/128,rows=(groups+65534)/65535;
    const PxU32 width=(groups+rows-1)/rows;
    input.rowSize=width*128;
    primitive.bind(target);
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    input.stage=stage;
    vkCmdPushConstants(target,primitive.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(input),&input);
    vkCmdDispatch(target,width,rows,1);
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,1,&barrier,0,NULL,0,NULL);
}

void TgsPrep::dispatch(VkCommandBuffer cmdBuffer, Stage stage)
{
    const PxU32 groups = (params.patches+127)/128;
    const PxU32 rows = (groups+65534)/65535;
    const PxU32 width = (groups+rows-1)/rows;
    params.rowSize = width*128;
    params.stage = stage;
    bind(cmdBuffer);
    vkCmdPushConstants(cmdBuffer,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(cmdBuffer,width,rows,1);
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmdBuffer,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,1,&barrier,0,NULL,0,NULL);
}
} }
