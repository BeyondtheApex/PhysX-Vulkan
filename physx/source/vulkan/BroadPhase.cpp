// SPDX-License-Identifier: Apache-2.0
#include "ComputePass.h"
#include "RigidShapeBroadPhase.h"
#include "RigidShapeData.h"
#include "SceneShapeCache.h"
#include "BpBroadPhase.h"
#include "PxSceneDesc.h"
#include "foundation/PxSort.h"
#include <atomic>
#include <limits>

namespace physx { namespace vk {

namespace {
const PxU32 shaderCode[] = {
#include "BroadPhase.inl"
};
struct Delta
{
    PxU32 id, group;
    float distance;
    PxU32 environment,ownerKey;
    PxBounds3 bounds;
};
struct ResidentDelta
{
    PxU32 id,group;
    float distance;
    PxU32 environment,ownerKey,index;
};
struct Params { PxU32 pass, capacity, shifts, pairLimit, width, src, count, stride, envBits, fromShapes, hostCount, denseFirst; };
static_assert(sizeof(Delta)==44 && sizeof(ResidentDelta)==24 && sizeof(Params)==48 &&
              sizeof(Bp::BroadPhasePair)==8, "SPIR-V layout mismatch");

// PxIsFinite on Windows promotes to double and calls _fpclass once per
// component. Inspect binary32 exponents without aliasing or reading beyond
// the last box. This matches PxIsFinite for signed zero and subnormals too.
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float)==4 &&
              sizeof(PxBounds3)==3*sizeof(PxU64),"binary32 bounds layout");

PX_FORCE_INLINE bool finiteDistance(float distance)
{
    PxU32 bits;
    PxMemCopy(&bits,&distance,sizeof(bits));
    return (bits & 0x7f800000u)!=0x7f800000u;
}

PX_FORCE_INLINE bool validBounds(const PxBounds3& box)
{
    PxU64 words[3];
    PxMemCopy(words,&box,sizeof(words));
    // Each masked exponent plus one sets its sign bit iff it was 255.
    // The sum fits within 32 bits, so no carry can cross a lane boundary.
    const PxU64 mask=0x7f8000007f800000ull,one=0x0080000000800000ull;
    const PxU64 flags=((words[0]&mask)+one) | ((words[1]&mask)+one) | ((words[2]&mask)+one);
    if(flags&0x8000000080000000ull) return false;
    if(box.minimum.x<=box.maximum.x && box.minimum.y<=box.maximum.y && box.minimum.z<=box.maximum.z)
        return true;
    return box.isValid(); // Keep the SDK's exact empty-box exception.
}

void sync(VkCommandBuffer cmd, VkPipelineStageFlags from, VkAccessFlags writes,
          VkPipelineStageFlags to, VkAccessFlags reads)
{
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = writes;
    barrier.dstAccessMask = reads;
    vkCmdPipelineBarrier(cmd, from, to, 0, 1, &barrier, 0, NULL, 0, NULL);
}
const VkPipelineStageFlags compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
const VkAccessFlags accessRW = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
const VkPipelineStageFlags transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;

class GpuBroadPhase final : public Bp::BroadPhase, private ComputePass
{
    Buffer input, history, tree, output, members;
    VkDescriptorSet alternates[2]={};
    PxArray<PxU32> groups; // API validation only. All overlap state lives on the device.
    PxArray<PxU32> environments,owners;
    PxU32 capacity = 0, created = 0, deleted = 0;
    const PxU32 limit;
    const PxU32 shifts, envBits;
    const bool sceneOwned;
    // Only consecutive compact updates may reuse the leaf permutation.
    // All leaves, parent bounds and transitions are recomputed every time.
    PxU32 reuseLeaves=0;
    PxU32 peakPairs=0;
    void publishPairs(const PxU32* counts)
    {
        created=counts[0];
        deleted=counts[1];
        if(!sceneOwned) return;
        peakPairs=PxMax(peakPairs,PxMax(created,deleted));
        // PxgAABBManager consumes actor pairs after PxgCudaBroadPhaseSap's
        // host ReportMore sort. Atomic append order changes island edge
        // allocation and thus the solver order for simultaneous contacts.
        auto* pairs=reinterpret_cast<Bp::BroadPhasePair*>(static_cast<PxU32*>(output.mapped)+4);
        const auto descending=[](const Bp::BroadPhasePair& a,const Bp::BroadPhasePair& b)
        {
            return a.mVolA!=b.mVolA ? a.mVolA>b.mVolA : a.mVolB>b.mVolB;
        };
        if(created>1) PxSort(pairs,created,descending);
        if(deleted>1) PxSort(pairs+limit,deleted,descending);
    }
    // Multiple after-integration tasks may report a scene failure.
    std::atomic<bool> failed{false};
    bool pending = false;
    VkCommandBuffer deferred=VK_NULL_HANDLE,transaction=VK_NULL_HANDLE;
    VkBuffer sharedStatus=VK_NULL_HANDLE;
    PxU32 deferredCount=0;
    void recordPasses(VkCommandBuffer target,PxU32 changes,bool rebase,bool fromShapes,PxU32 resident=0,PxU32 denseFirst=PX_MAX_U32);

    bool grow(PxU32 requested);
    bool execute(PxU32 changes, bool rebase = false,PxU32 resident=0,PxU32 denseFirst=PX_MAX_U32);
    bool checkCapacity(const PxU32* counters);
    bool compactUpdate(const Bp::BroadPhaseUpdateData& d) const;
    Bp::BroadPhaseUpdateError::Enum validate(const Bp::BroadPhaseUpdateData& data) const;

public:
    SceneShapeCache integrated;
    GpuBroadPhase(Context& context, PxU32 maxPairs, const PxGpuBroadPhaseDesc& d, bool fromScene)
        : ComputePass(context), limit(maxPairs),
          shifts(d.gpuBroadPhaseNbBitsShiftX | (PxU32(d.gpuBroadPhaseNbBitsShiftY)<<8) | (PxU32(d.gpuBroadPhaseNbBitsShiftZ)<<16)),
          envBits(d.gpuBroadPhaseNbBitsEnvIDX | (PxU32(d.gpuBroadPhaseNbBitsEnvIDY)<<8) | (PxU32(d.gpuBroadPhaseNbBitsEnvIDZ)<<16)),
          sceneOwned(fromScene)
    {
    }
    ~GpuBroadPhase() override
    {
        members.destroy(device);
        input.destroy(device);
        history.destroy(device);
        tree.destroy(device);
        output.destroy(device);
        integrated.destroy(device);
    }
    bool init();
    PxU32 pairDemand() const { return peakPairs; }
    bool hasFailed() const { return failed; }
    Context& context() { return ctx; }
    void fail() { failed=true; }
    PxBroadPhaseType::Enum getType() const override { return PxBroadPhaseType::eGPU; }
    void release() override { PX_DELETE_THIS; }
    void preBroadPhase(const Bp::BroadPhaseUpdateData&) override {}
    void update(PxcScratchAllocator*, const Bp::BroadPhaseUpdateData&, PxBaseTask*) override;
    void fetchBroadPhaseResults() override;
    bool recordShapes(VkCommandBuffer target,const Buffer& cache,PxU32 count,const Buffer& status,bool delay=false);
    bool commitShapes(VkCommandBuffer target);
    void discardShapes(VkCommandBuffer target);
    const Bp::BroadPhasePair* getCreatedPairs(PxU32& n) const override
    {
        n = created;
        return reinterpret_cast<const Bp::BroadPhasePair*>(static_cast<const PxU32*>(output.mapped)+4);
    }
    const Bp::BroadPhasePair* getDeletedPairs(PxU32& n) const override
    {
        n = deleted;
        return reinterpret_cast<const Bp::BroadPhasePair*>(static_cast<const PxU32*>(output.mapped)+4+2*limit);
    }
    void freeBuffers() override { created = deleted = 0; }
    void shiftOrigin(const PxVec3&, const PxBounds3*, const PxReal*) override;
#if PX_CHECKED
    Bp::BroadPhaseUpdateError::Enum isValid(const Bp::BroadPhaseUpdateData& data) const override
    {
        return validate(data);
    }
#endif
};

bool GpuBroadPhase::init()
{
    // CPU sorting of the two pair lists needs random reads and writes.
    if(!output.create(ctx, 16ull + 16ull*limit, true, false, true)) return false;
    return ComputePass::create(shaderCode,sizeof(shaderCode),sizeof(Params),4,sceneOwned ? alternates : nullptr,sceneOwned ? 2u : 0u);
}

bool GpuBroadPhase::grow(PxU32 requested)
{
    if(requested <= capacity) return true;
    PxU32 n = 1;
    while(n < requested && n < BP_INVALID_BP_HANDLE) n <<= 1;
    if(n < requested || 80ull*n > ctx.properties.limits.maxStorageBufferRange)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,
            "Broadphase capacity %u exceeds device storage range", requested);
        return false;
    }
    Buffer next, scratch, upload;
    bool ok = next.create(ctx,80ull*n,false) && scratch.create(ctx,64ull*n,false) &&
              upload.create(ctx,sizeof(Delta)*VkDeviceSize(n),true) && begin();
    if(ok)
    {
        if(capacity)
        {
            sync(cmd,compute,VK_ACCESS_SHADER_WRITE_BIT,transfer,VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy copy = {0,0,history.size};
            vkCmdCopyBuffer(cmd,history.handle,next.handle,1,&copy);
        }
        vkCmdFillBuffer(cmd,next.handle,history.size,next.size-history.size,0);
        sync(cmd,transfer,VK_ACCESS_TRANSFER_WRITE_BIT,compute,accessRW);
        ok = finish() && owners.resize(n,0u) && environments.resize(n,PX_INVALID_U32) && groups.resize(n,PX_INVALID_BP_FILTER_GROUP);
    }
    if(!ok)
    {
        next.destroy(device);
        scratch.destroy(device);
        upload.destroy(device);
        return false;
    }
    history.destroy(device);
    tree.destroy(device);
    input.destroy(device);
    history = next;
    tree = scratch;
    input = upload;
    capacity = n;
    const Buffer* buffers[] = {&input,&history,&tree,&output};
    updateBindings(buffers,4);
    return true;
}

bool GpuBroadPhase::execute(PxU32 changes, bool rebase,PxU32 resident,PxU32 denseFirst)
{
    if(!begin()) return false;
    PxMemZero(output.mapped,16);
    recordPasses(cmd,changes,rebase,false,resident,denseFirst);
    return finish();
}

void GpuBroadPhase::recordPasses(VkCommandBuffer target,PxU32 changes,bool rebase,bool fromShapes,PxU32 resident,PxU32 denseFirst)
{
    if(resident)
    {
        // Pass 0 does not need the tree. Reuse that binding to stay at
        // four storage descriptors, even for mixed CPU/device changes.
        const Buffer* buffers[]={&input,&history,&integrated.gpu,&output};
        updateBindings(buffers,4,alternates[0]);
        bind(target,alternates[0]);
    }
    else bind(target);
    Params p = {0,capacity,shifts,limit,0,0,0,0,envBits,PxU32(fromShapes),changes-resident,denseFirst};
    auto dispatch = [&](PxU32 pass, PxU32 count, PxU32 width)
    {
        sync(target,compute,VK_ACCESS_SHADER_WRITE_BIT,compute,accessRW);
        PxU32 blocks = PxMin((count+127)/128, ctx.properties.limits.maxComputeWorkGroupCount[0]);
        p.pass = pass;
        p.count = count;
        p.stride = blocks*128;
        p.width = width;
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,blocks,1,1);
    };
    if(fromShapes) dispatch(8,changes,0);
    dispatch(0,changes,0);
    if(resident) bind(target);
    if(denseFirst==PX_MAX_U32) reuseLeaves=0;
    if(rebase)
    {
        dispatch(6,changes,0);
        return;
    }
    // Reuse the staging binding for the transient membership lists and
    // merged swept bounds. Keep the four-storage-buffer device baseline.
    const bool grouped=members.handle!=VK_NULL_HANDLE;
    if(grouped)
    {
        const Buffer* buffers[]={&members,&history,&tree,&output};
        updateBindings(buffers,4,alternates[1]);
        bind(target,alternates[1]);
        dispatch(9,capacity,0);
        dispatch(10,capacity,0);
    }
    if(denseFirst!=PX_MAX_U32 && reuseLeaves) p.src=2*capacity;
    else
    {
        dispatch(1,capacity,PxU32(grouped));
        for(PxU32 width=1; width<capacity; width*=2)
        {
            dispatch(2,capacity,width);
            p.src = capacity-p.src;
        }
    }
    dispatch(3,capacity,PxU32(grouped));
    for(PxU32 width=capacity/2; width; width/=2)
        dispatch(4,width,width);
    if(grouped)
    {
        dispatch(11,capacity,0);
        bind(target);
    }
    else dispatch(5,changes,0);
    if(!deferred) dispatch(6,changes,0);
    if(fromShapes) dispatch(7,1,0);
    sync(target,compute,VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
}

bool GpuBroadPhase::recordShapes(VkCommandBuffer target,const Buffer& cache,PxU32 n,const Buffer& status,bool delay)
{
    if(failed || pending || !target || !n || n>capacity || !cache.handle || !status.handle ||
       cache.size<VkDeviceSize(n)*sizeof(RigidShapeResult) || status.size<4 ||
       cache.size>ctx.properties.limits.maxStorageBufferRange || cache.handle==status.handle ||
       (cache.memory && cache.memory==status.memory)) return false;
    const Buffer* buffers[]={&cache,&history,&tree,&output};
    updateBindings(buffers,4);
    created=deleted=0;
    pending=true;
    if(delay)
    {
        transaction=deferred=target;
        sharedStatus=status.handle;
        deferredCount=n;
    }
    sync(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_WRITE_BIT,
         transfer|compute,VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT);
    vkCmdFillBuffer(target,output.handle,0,12,0);
    const VkBufferCopy in={0,12,4};
    vkCmdCopyBuffer(target,status.handle,output.handle,1,&in);
    sync(target,transfer,VK_ACCESS_TRANSFER_WRITE_BIT,compute,accessRW);
    recordPasses(target,n,false,true);
    sync(target,compute,VK_ACCESS_SHADER_WRITE_BIT,transfer,VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT);
    const VkBufferCopy out={12,0,4};
    vkCmdCopyBuffer(target,output.handle,status.handle,1,&out);
    sync(target,compute|transfer,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT);
    return true;
}

bool GpuBroadPhase::commitShapes(VkCommandBuffer target)
{
    if(!target || target!=deferred) return false;
    sync(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_WRITE_BIT,
         transfer,VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT);
    const VkBufferCopy copy={0,12,4};
    vkCmdCopyBuffer(target,sharedStatus,output.handle,1,&copy);
    sync(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_WRITE_BIT,compute,accessRW);
    const PxU32 blocks=PxMin((deferredCount+127)/128,ctx.properties.limits.maxComputeWorkGroupCount[0]);
    const Params p={6,capacity,shifts,limit,0,0,deferredCount,blocks*128,envBits,1,deferredCount,PX_MAX_U32};
    bind(target);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,blocks,1,1);
    sync(target,compute|transfer,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT);
    deferred=VK_NULL_HANDLE;
    return true;
}

void GpuBroadPhase::discardShapes(VkCommandBuffer target)
{
    if(!target || target!=transaction) return;
    const Buffer* buffers[]={&input,&history,&tree,&output};
    updateBindings(buffers,4);
    transaction=deferred=VK_NULL_HANDLE;
    pending=false;
}

void GpuBroadPhase::fetchBroadPhaseResults()
{
    if(!pending || deferred) return;
    transaction=VK_NULL_HANDLE;
    const PxU32* counters=static_cast<const PxU32*>(output.mapped);
    if(counters[3]==0)
    {
        publishPairs(counters);
    }
    const Buffer* buffers[]={&input,&history,&tree,&output};
    updateBindings(buffers,4);
    pending=false;
}


Bp::BroadPhaseUpdateError::Enum GpuBroadPhase::validate(const Bp::BroadPhaseUpdateData& d) const
{
    typedef Bp::BroadPhaseUpdateError E;
    const PxU32* lists[] = {d.getCreatedHandles(),d.getUpdatedHandles(),d.getRemovedHandles()};
    const PxU32 sizes[] = {d.getNumCreatedHandles(),d.getNumUpdatedHandles(),d.getNumRemovedHandles()};
    if((sizes[0] || sizes[1]) && (!d.getAABBs() || !d.getGroups())) return E::eMISSING_DATA;
    for(PxU32 k=0; k<3; ++k)
    {
        if(sizes[k] && !lists[k]) return E::eMISSING_DATA;
        for(PxU32 i=0; i<sizes[k]; ++i)
        {
            PxU32 id = lists[k][i];
            if(id >= d.getCapacity()) return E::eOUT_OF_BOUNDS;
            if(i && lists[k][i-1] >= id) return E::eINVALID_ORDER;
            bool present = id < groups.size() && groups[id] != PX_INVALID_BP_FILTER_GROUP;
            if(!k && present) return E::eALREADY_ADDED;
            if(k && !present) return E::eNOT_IN_DATABASE;
            if(k==2) continue;
            const PxU32 key=d.getAggregateOwner(id),index=key&0x1fffffffu;
            if(key && (!sceneOwned || !index || index>d.getCapacity() || index-1==id || key>=0x40000000u))
                return E::eINVALID_GROUP;
            if(d.getGroups()[id] == Bp::FilterGroup::eINVALID ||
               (k && PxU32(d.getGroups()[id]) != groups[id])) return E::eINVALID_GROUP;
            if(!validBounds(d.getAABBs()[id])) return E::eINVALID_BOUNDS;
            if(d.getContactDistance() && !finiteDistance(d.getContactDistance()[id])) return E::eNON_FINITE_BOUNDS;
        }
    }
    PxU32 i=0, j=0;
    while(i<sizes[1] && j<sizes[2])
    {
        if(lists[1][i]==lists[2][j]) return E::eUPDATED_AND_REMOVED;
        if(lists[1][i]<lists[2][j]) ++i;
        else ++j;
    }
    return E::eNO_ERROR;
}

// A full, contiguous update can reuse the GPU's permutation of the same
// handles. Prove a bijection using the live inverse map and exact bounds.
// This is also the validation pass. Any miss runs the regular validator
// to retain all edit, removal, aggregate and error paths.
bool GpuBroadPhase::compactUpdate(const Bp::BroadPhaseUpdateData& d) const
{
    const PxU32 n=d.getNumUpdatedHandles();
    if(!sceneOwned || !integrated.published || members.handle || n<4096 ||
       n!=integrated.active.size() || d.getNumCreatedHandles() || d.getNumRemovedHandles() ||
       !d.getAABBs() || !d.getGroups() || !d.getContactDistance() || !d.getUpdatedHandles() ||
       d.getCapacity()>capacity || n>d.getCapacity() || !integrated.gpu.handle ||
       integrated.gpu.size<64ull*n+16ull*((n+3ull)/4)) return false;
    const PxU32 first=d.getUpdatedHandles()[0];
    if(first>d.getCapacity()-n || first+n>integrated.indices.size()) return false;
    const PxU32* ids=d.getUpdatedHandles();
    if(ids[n-1]!=first+n-1) return false;
    for(PxU32 i=0;i<n;++i)
    {
        const PxU32 id=first+i;
        if(ids[i]!=id || groups[id]==PX_INVALID_BP_FILTER_GROUP ||
           groups[id]!=PxU32(d.getGroups()[id]) || d.getAggregateOwner(id) ||
           !validBounds(d.getAABBs()[id]) || !finiteDistance(d.getContactDistance()[id]) ||
           integrated.match(id,d.getAABBs()[id])==PX_MAX_U32) return false;
    }
    return true;
}

bool GpuBroadPhase::checkCapacity(const PxU32* counters)
{
    if(counters[2])
    {
        failed = sceneOwned;
        PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,
            "Vulkan broadphase update rolled back: found/lost pair capacity %u exceeded (created %u, deleted %u)",
            limit,counters[0],counters[1]);
        return false;
    }
    return true;
}

void GpuBroadPhase::update(PxcScratchAllocator*, const Bp::BroadPhaseUpdateData& d, PxBaseTask*)
{
    created = deleted = 0;
    if(pending)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Fetch pending Vulkan shape update before modifying leaves");
        return;
    }
    if(failed)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Vulkan broadphase requires recreation after device failure");
        return;
    }
    if(compactUpdate(d))
    {
        const PxU32 first=d.getUpdatedHandles()[0],n=d.getNumUpdatedHandles();
        const size_t bytes=sizeof(PxU32)*size_t(n);
        auto* data=static_cast<PxU32*>(input.mapped);
        PxMemCopy(data,d.getContactDistance()+first,bytes);
        if(d.getEnvIDs()) PxMemCopy(data+n,d.getEnvIDs()+first,bytes);
        else PxMemSet(data+n,0xff,bytes);
        if(!execute(n,false,n,first)) { failed=true; return; }
        const PxU32* counters=static_cast<const PxU32*>(output.mapped);
        if(!checkCapacity(counters)) return;
        if(d.getEnvIDs()) PxMemCopy(environments.begin()+first,d.getEnvIDs()+first,bytes);
        reuseLeaves=reuseLeaves ? reuseLeaves-1 : 7;
        publishPairs(counters);
        return;
    }
    const auto error = validate(d);
    if(error != Bp::BroadPhaseUpdateError::eNO_ERROR)
    {
        failed = sceneOwned;
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Invalid Vulkan broadphase update (%u)",PxU32(error));
        return;
    }
    const PxU32 changes = d.getNumCreatedHandles()+d.getNumUpdatedHandles()+d.getNumRemovedHandles();
    if(!changes) return;
    if(!grow(d.getCapacity()))
    {
        failed = sceneOwned;
        PxGetFoundation().error(PxErrorCode::eOUT_OF_MEMORY,PX_FL,"Unable to grow Vulkan broadphase storage");
        return;
    }
    Delta* entries = static_cast<Delta*>(input.mapped);
    auto* end=reinterpret_cast<ResidentDelta*>(entries+capacity);
    bool grouped=members.handle!=VK_NULL_HANDLE;
    PxU32 hostCount=0,resident=0;
    for(PxU32 i=0; i<changes; ++i)
    {
        if(i < d.getNumCreatedHandles()+d.getNumUpdatedHandles())
        {
            const PxU32 id = i<d.getNumCreatedHandles() ? d.getCreatedHandles()[i]
                : d.getUpdatedHandles()[i-d.getNumCreatedHandles()];
            const PxU32 index=integrated.match(id,d.getAABBs()[id]);
            const PxU32 group=PxU32(d.getGroups()[id]),env=d.getEnvIDs() ? d.getEnvIDs()[id] : PX_INVALID_U32;
            const PxU32 ownerKey=d.getAggregateOwner(id);
            grouped|=ownerKey!=0;
            const float distance=d.getContactDistance() ? d.getContactDistance()[id] : 0.f;
            if(index!=PX_MAX_U32)
            {
                *--end={id,group,distance,env,ownerKey,index};
                ++resident;
            }
            else entries[hostCount++]={id,group,distance,env,ownerKey,d.getAABBs()[id]};
        }
        else
        {
            const PxU32 id = d.getRemovedHandles()[i-d.getNumCreatedHandles()-d.getNumUpdatedHandles()];
            entries[hostCount++] = {id,PX_INVALID_BP_FILTER_GROUP,0.0f,PX_INVALID_U32,0u,PxBounds3(PxVec3(0.0f),PxVec3(0.0f))};
        }
    }
    if(grouped && members.size<32ull*capacity)
    {
        Buffer next;
        if(!sceneOwned || !next.create(ctx,32ull*capacity,false))
        {
            failed=sceneOwned;
            PxGetFoundation().error(PxErrorCode::eOUT_OF_MEMORY,PX_FL,"Unable to grow Vulkan aggregate storage");
            return;
        }
        members.destroy(device);
        members=next;
    }
    if(!execute(changes,false,resident)) { failed = true; return; }
    const PxU32* counters = static_cast<const PxU32*>(output.mapped);
    if(!checkCapacity(counters)) return;
    // Avoid reading write-combined staging memory from the CPU.
    for(PxU32 i=0; i<d.getNumCreatedHandles(); ++i)
    {
        const PxU32 id = d.getCreatedHandles()[i];
        groups[id] = PxU32(d.getGroups()[id]);
        owners[id] = d.getAggregateOwner(id);
        environments[id] = d.getEnvIDs() ? d.getEnvIDs()[id] : PX_INVALID_U32;
    }
    if(d.getEnvIDs())
        for(PxU32 i=0; i<d.getNumUpdatedHandles(); ++i)
        {
            const PxU32 id = d.getUpdatedHandles()[i];
            owners[id] = d.getAggregateOwner(id);
            environments[id] = d.getEnvIDs()[id];
        }
    for(PxU32 i=0; i<d.getNumRemovedHandles(); ++i)
        groups[d.getRemovedHandles()[i]] = PX_INVALID_BP_FILTER_GROUP;
    publishPairs(counters);
}

void GpuBroadPhase::shiftOrigin(const PxVec3&, const PxBounds3* bounds, const PxReal* distances)
{
    if(pending)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Fetch pending Vulkan shape update before rebasing");
        return;
    }
    if(!capacity || failed) return;
    Delta* entries = static_cast<Delta*>(input.mapped);
    PxU32 n = 0;
    for(PxU32 id=0; id<capacity; ++id)
        if(groups[id]!=PX_INVALID_BP_FILTER_GROUP)
            entries[n++] = {id,groups[id],distances ? distances[id] : 0.0f,environments[id],owners[id],bounds[id]};
    if(n && !execute(n,true)) failed = true;
}
} // anonymous namespace

bool recordShapeBroadPhase(Bp::BroadPhase& bp,VkCommandBuffer target,const Buffer& cache,
                           PxU32 count,const Buffer& directState)
{
    return static_cast<GpuBroadPhase&>(bp).recordShapes(target,cache,count,directState);
}

bool beginShapeQueries(Bp::BroadPhase& bp,VkCommandBuffer cmd,const Buffer& cache,PxU32 n,const Buffer& status)
{
    return static_cast<GpuBroadPhase&>(bp).recordShapes(cmd,cache,n,status,true);
}

bool finishShapeQueries(Bp::BroadPhase& bp,VkCommandBuffer cmd)
{
    return static_cast<GpuBroadPhase&>(bp).commitShapes(cmd);
}

void discardShapeQueries(Bp::BroadPhase& bp,VkCommandBuffer cmd)
{
    static_cast<GpuBroadPhase&>(bp).discardShapes(cmd);
}

PxU32 broadPhasePairDemand(const Bp::BroadPhase& bp)
{
    return static_cast<const GpuBroadPhase&>(bp).pairDemand();
}

bool hasBroadPhaseError(const Bp::BroadPhase& bp)
{
    return static_cast<const GpuBroadPhase&>(bp).hasFailed();
}

Context& sceneDevice(Bp::BroadPhase& bp) { return static_cast<GpuBroadPhase&>(bp).context(); }
SceneShapeCache& shapeCache(Bp::BroadPhase& bp) { return static_cast<GpuBroadPhase&>(bp).integrated; }
void failScene(Bp::BroadPhase& bp) { static_cast<GpuBroadPhase&>(bp).fail(); }

static Bp::BroadPhase* makeBroadPhase(PxVulkanContext& context, PxU32 limit, const PxGpuBroadPhaseDesc& config, bool fromScene)
{
    GpuBroadPhase* bp = PX_NEW(GpuBroadPhase)(static_cast<Context&>(context),limit,config,fromScene);
    if(bp->init()) return bp;
    bp->release();
    return NULL;
}

Bp::BroadPhase* createBroadPhase(const PxBroadPhaseDesc& desc, PxVulkanContext& context)
{
    return makeBroadPhase(context,desc.mFoundLostPairsCapacity,PxGpuBroadPhaseDesc(),false);
}

Bp::BroadPhase* createSceneBroadPhase(const PxSceneDesc& desc, PxVulkanContext& context)
{
    return makeBroadPhase(context,desc.gpuDynamicsConfig.foundLostPairsCapacity,
        desc.gpuBroadPhaseDesc ? *desc.gpuBroadPhaseDesc : PxGpuBroadPhaseDesc(),true);
}
} }
