// SPDX-License-Identifier: Apache-2.0
#include "SceneBodies.h"
#include <cstring>

namespace physx { namespace vk {
namespace {
constexpr VkPipelineStageFlags gpu=VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr VkAccessFlags writes=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
void order(VkCommandBuffer target,bool toHost=false)
{
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=writes;
    barrier.dstAccessMask=toHost ? VK_ACCESS_HOST_READ_BIT :
        writes|VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(target,gpu,toHost ? VK_PIPELINE_STAGE_HOST_BIT : gpu,0,1,&barrier,0,NULL,0,NULL);
}
}

SceneBodies::~SceneBodies()
{
    previous.destroy(exchange.device);
    resident.destroy(exchange.device);
    packet.destroy(exchange.device);
    scratch.destroy(exchange.device);
    spare.destroy(exchange.device);
}

bool SceneBodies::init()
{
    static_assert(sizeof(Result)==112 && sizeof(Params)==44,"scene exchange layout");
    static const PxU32 code[]={
#include "SceneBodies.inl"
    };
    return exchange.create(code,sizeof(code),sizeof(Params),2);
}

VkDeviceSize SceneBodies::resultsEnd() const
{
    return VkDeviceSize(slots.size()-start)*sizeof(Result);
}

bool SceneBodies::grow(Buffer& dst,VkDeviceSize bytes,bool host)
{
    if(dst.size>=bytes) return true;
    const VkDeviceSize limit=exchange.ctx.properties.limits.maxStorageBufferRange;
    if(bytes>limit) return false;
    const VkDeviceSize size=PxMin(limit,PxMax<VkDeviceSize>(256,bytes+bytes/2));
    Buffer next;
    // publish() reads the full 112-byte result for every mirrored body.
    if(!next.create(exchange.ctx,size,host,false,host))
    {
        next.destroy(exchange.device);
        return false;
    }
    if(&dst==&resident) previous=dst; // Retain source through the migration fence.
    else dst.destroy(exchange.device);
    dst=next;
    return true;
}

bool SceneBodies::prepare(PxU32 nodes,PxU32 firstDynamic,PxU32 total,bool accelerations,bool recoverable,
                          bool* provisional)
{
    if(!exchange.pipeline || !firstDynamic || firstDynamic>total || (firstDynamic==total && !deviceMotion()) || total-1>nodes) return false;
    restoreMotion(); // before changing the slot table, packet or ownership
    const VkDeviceSize sceneBytes=FrameStream::bytes(nodes,total);
    if(sceneBytes>exchange.ctx.properties.limits.maxStorageBufferRange) return false;
    compareHeaders=deviceMotion() && total>=4096 && publishedHeaders==total;
    // On the previous successful Direct frame with no edits, every
    // dynamic header had bodyFlags=0, reserved=2*total and zero sleep
    // fields. Slot zero is the same static sentinel. No readback or
    // in-place patching of these headers occurs in this mode.
    // Ordinary download overwrites both packet buffers. Only the
    // resident allocation, never the packet, survives in this mode.
    const bool stableSlots=!deviceMotion() && !accelerations && total>=4096 && publishedHeaders==total;
    const bool candidate=provisional && (compareHeaders || stableSlots) && !recoverable && nodes==capacity &&
                         resident.handle && resident.size>=sceneBytes &&
                         slots.size()==total && start==1 && firstDynamic==1 && !rows &&
                         !retired.size() && canSample();
    publishedHeaders=0;
    previous.destroy(exchange.device);
    transactional=deviceMotion() && recoverable;
    if(transactional)
    {
        checkpointCapacity=capacity;
        if(!checkpoint.resize(known.size())) return false;
        if(known.size()) PxMemCopy(checkpoint.begin(),known.begin(),known.size());
        PxSwap(resident,spare);
    }
    else spare.destroy(exchange.device);
    retained=PxMin(capacity,nodes);
    previousSlots=capacity==nodes ? slots.size() : 0;
    capacity=nodes;
    start=firstDynamic;
    rows=staged=0;
    // Direct consumers load acceleration from the device node table.
    if(deviceMotion()) accelerations=false;
    reportAccelerations=accelerations;
    reportCount=inactiveBase=0;
    if(!accelerations)
    {
        reportOwners.clear();
        reportMap.clear();
        priorActive=0;
    }
    if(!slots.resize(total) || !mirror.resize(nodes) || !known.resize(nodes,Empty) || !retired.reserve(nodes)) return false;
    if(!candidate) PxMemZero(slots.begin(),size_t(total)*sizeof(TgsBodySlot));
    const VkDeviceSize uploadBytes=VkDeviceSize(total)*sizeof(TgsBodySlot)+VkDeviceSize(total-start)*sizeof(TgsBodySim)+
                                   ((VkDeviceSize(retired.size())+3)/4)*16;
    const PxU32 activeCount=total-start;
    const PxU32 maxReports=accelerations ? PxMin(capacity,activeCount+priorActive) : 0;
    if(accelerations && (!reportMap.resize(nodes,PX_MAX_U32) || !reportOwners.reserve(maxReports))) return false;
    const VkDeviceSize downloadBytes=deviceMotion()?0:resultsEnd()+VkDeviceSize(maxReports)*32;
    // IDs of bodies leaving the active set must survive both halves of
    // the exchange, so place them after the overlapping input/output area.
    inactiveBase=PxU32(PxMax(uploadBytes,downloadBytes)/16);
    const PxU32 maxInactive=maxReports ? maxReports-activeCount : 0;
    seeds.clear();
    if(inserted.size() && !seeds.reserve(inserted.size())) return false;
    const VkDeviceSize scratchBytes=(VkDeviceSize(inactiveBase)+(maxInactive+3)/4)*16;
    const VkDeviceSize packetBytes=scratchBytes+VkDeviceSize(PxMin(inserted.size(),nodes-activeCount))*sizeof(TgsBodySim);
    if(packetBytes>packet.size || scratchBytes>scratch.size) compareHeaders=false;
    if(candidate && !(compareHeaders || stableSlots)) PxMemZero(slots.begin(),size_t(total)*sizeof(TgsBodySlot));
    if(provisional) *provisional=candidate && (compareHeaders || stableSlots);
    if(!grow(resident,sceneBytes,false) || !grow(packet,packetBytes,true) || !grow(scratch,scratchBytes,false)) return false;
    if(transactional)
    {
        // The old spare can be smaller than the new scene. Discard that
        // allocation, then migrate from the last successful bank.
        previous.destroy(exchange.device);
        PxSwap(previous,spare);
        // Prime the empty alternate bank before the first mixed solve.
        // It must never become a migration source or a rollback target.
        if(!previous.handle && sceneBytes<=65536 && !grow(spare,sceneBytes,false)) return false;
    }
    if(previous.handle) previousSlots=0;
    const Buffer* bindings[]={&resident,&scratch};
    exchange.updateBindings(bindings,2);
    return true;
}

void SceneBodies::reject()
{
    // Called after the submission fence and before publishing any state.
    // Normal scenes can rebuild from the SDK. Device motion must keep the
    // last successful bank, including acceleration and unconsumed loads.
    if(!transactional)
    {
        PX_ASSERT(!deviceMotion());
        for(PxU32 i=start;i<slots.size();++i) retire(slots[i].node);
        return;
    }
    PxSwap(resident,previous);
    PxSwap(previous,spare);
    capacity=checkpointCapacity;
    known.swap(checkpoint);
    for(PxU32 i=start;i<slots.size();++i)
    {
        const PxU32 node=slots[i].node;
        if(hasBody(node)) known[node]|=Refresh;
    }
    slots.clear();
    transactional=false;
}

void SceneBodies::retire(PxU32 node)
{
    // Removal is independent of whether the actor participated in the last
    // solve. Node IDs and even the PxsRigidBody allocation can both be reused.
    if(inserted.size()) inserted.erase(node);
    if(!hasBody(node)) return;
    known[node]=Empty;
    retired.pushBack(node);
}

// Newly inserted kinematics and inactive bodies have no dynamic slot.
// Seed their device snapshot before allowing direct edits, even when no
// dynamic actors were scheduled in the first step.
bool SceneBodies::seed(PxU32 node,const TgsBodySim& body)
{
    if(!deviceMotion() || node>=capacity || known[node]!=Empty) return false;
    const VkDeviceSize startByte=VkDeviceSize(inactiveBase)*16;
    const VkDeviceSize src=startByte+VkDeviceSize(seeds.size())*sizeof(body);
    if(src+sizeof(body)>packet.size) return false;
    seeds.pushBack({src,VkDeviceSize(node)*sizeof(body),sizeof(body)});
    mirror[node]=body;
    PxMemCopy(static_cast<PxU8*>(packet.mapped)+src,&body,sizeof(body));
    known[node]=Staged;
    return true;
}

bool SceneBodies::stage(PxU32 slot,const TgsBodySim& body)
{
    if(slot!=start+staged || slot>=slots.size()) return false;
    auto& header=slots[slot];
    const PxU32 node=header.node;
    if(node>=capacity || known[node]==Staged) return false;
    // Use the two scratch words only in transit. The compute pass restores
    // the normal solver slot layout and applies the payload in row order.
    header.reserved=2*slots.size()+rows;
    header.bodyFlags=0;
    auto* dst=static_cast<PxU8*>(packet.mapped);
    auto* shadow=reinterpret_cast<PxU8*>(&mirror[node]);
    const auto* src=reinterpret_cast<const PxU8*>(&body);
    // Mirror mode publishes the solver result back into both copies. In
    // the common case with no subsequent SDK edits, compare the complete
    // packed record once. Compare bits, including signed zeros. A newly
    // inserted node has no rows to preserve, even after ID recycling.
    if(!known[node])
    {
        header.bodyFlags=0x3fffu;
        PxMemCopy(dst+16*header.reserved,src,sizeof(body));
        PxMemCopy(shadow,src,sizeof(body));
        rows+=14;
        known[node]=Staged;
        ++staged;
        return true;
    }
    // In Direct mode shadow remembers the last SDK upload. Equal bytes
    // imply no host edits. The newer motion rows remain on the GPU.
    if(known[node]==Resident && !std::memcmp(shadow,src,sizeof(body)))
    {
        known[node]=Staged;
        ++staged;
        return true;
    }
    // Device-owned motion is initialized once per node lifetime. Do
    // not upload stale SDK velocities when changing inverse mass or
    // penetration bias. Shared rows are merged by SceneBodies.slang.
    const bool reset=(known[node]&Kinematic)!=0;
    const bool maskReady=(known[node]&MaskReady)!=0;
    const bool preserve=deviceMotion() && ((known[node]&Resident) || reset);
    for(PxU32 j=0;j<14;++j)
    {
        const bool replace=reset && (j<2 || j>=12);
        if(!replace && preserve && (j==4 || j==5 || j==7 || j==8 || j>=12)) continue;
        const PxU32 skip=preserve && j<2?12u:0u;
        if(!replace && !(known[node]&Refresh) && !std::memcmp(shadow+16*j+skip,src+16*j+skip,16-skip)) continue;
        header.bodyFlags|=1u<<j;
        PxMemCopy(dst+16*(2*slots.size()+rows),src+16*j,16);
        PxMemCopy(shadow+16*j,src+16*j,16);
        ++rows;
    }
    if(preserve && header.bodyFlags) header.bodyFlags|=1u<<31;
    if(reset) header.bodyFlags|=(3u<<29)|(maskReady?1u<<28:0);
    known[node]=Staged;
    ++staged;
    return true;
}

void SceneBodies::dispatch(VkCommandBuffer target,PxU32 stageIndex,PxU32 count,float invDt)
{
    const PxU32 groups=(count+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
    const Params p={capacity,start,slots.size(),retired.size(),2*slots.size()+rows,stageIndex,width*128,reportCount,inactiveBase,
                    previousSlots,invDt};
    vkCmdPushConstants(target,exchange.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,width,height,1);
}

bool SceneBodies::upload(VkCommandBuffer target,bool retainedSlots)
{
    if(retainedSlots)
    {
        // No changes to apply or publish. Keep Resident throughout the
        // exchange. Duplicate nodes were excluded by the inverse map.
        if(!target || (deviceMotion() && !compareHeaders) || start!=1 || staged || rows || retired.size() ||
           transactional || !canSample() || reportAccelerations || seeds.size() ||
           previous.handle || retained!=capacity || previousSlots!=slots.size()) return false;
        staged=slots.size()-start;
        // Same resident allocation, verified order, no edits, migration
        // or retirement. Make earlier writes visible to TgsPre, which
        // checks every retained inverse entry and resets transient slots.
        order(target);
        return true;
    }
    if(!target || !capacity || staged!=slots.size()-start) return false;
    // With an identical slot count every staged row, seed or retirement
    // is beyond the header. Compare the complete header, including node
    // order, thresholds and island counts. The private device scratch
    // is read-only between uploads in Direct mode. A header match here
    // does not prove that the resident map can also be retained.
    const size_t headerBytes=size_t(slots.size())*sizeof(TgsBodySlot);
    const bool reuse=compareHeaders && !reportAccelerations && !rows && !retired.size() &&
                     std::memcmp(packet.mapped,slots.begin(),headerBytes)==0;
    if(!reuse) PxMemCopy(packet.mapped,slots.begin(),headerBytes);
    if(retired.size())
    {
        auto* tail=static_cast<PxU8*>(packet.mapped)+16*(2*slots.size()+rows);
        PxMemCopy(tail,retired.begin(),size_t(retired.size())*4);
    }
    if(reportAccelerations)
    {
        for(PxU32 node:reportOwners)
            if(node<capacity) reportMap[node]=PX_MAX_U32;
        PxU32 leaving=0;
        for(PxU32 i=0;i<priorActive;++i)
        {
            const PxU32 node=reportOwners[i];
            if(node<capacity && known[node]==Resident) reportOwners[leaving++]=node;
        }
        reportCount=staged+leaving;
        if(!reportOwners.resize(reportCount)) return false;
        if(leaving)
        {
            const size_t bytes=size_t(leaving)*sizeof(PxU32);
            PxMemCopy(static_cast<PxU32*>(packet.mapped)+4*inactiveBase,reportOwners.begin(),bytes);
            PxMemMove(reportOwners.begin()+staged,reportOwners.begin(),bytes);
        }
        for(PxU32 i=0;i<staged;++i) reportOwners[i]=slots[start+i].node;
        for(PxU32 i=0;i<reportCount;++i) reportMap[reportOwners[i]]=i;
        priorActive=staged;
    }
    order(target);
    // Slots, changed rows and retired IDs form a dense prefix. Leaving
    // IDs live past the result area and survive both shader passes.
    const VkDeviceSize used=VkDeviceSize(slots.size())*sizeof(TgsBodySlot)+VkDeviceSize(rows)*16+
                            VkDeviceSize(retired.size())*sizeof(PxU32);
    VkBufferCopy regions[2]={{0,0,used}};
    PxU32 count=1;
    if(reportCount>staged)
    {
        const VkDeviceSize offset=VkDeviceSize(inactiveBase)*16;
        regions[count++]={offset,offset,VkDeviceSize(reportCount-staged)*sizeof(PxU32)};
    }
    if(!reuse) vkCmdCopyBuffer(target,packet.handle,scratch.handle,count,regions);
    const VkDeviceSize prefix=VkDeviceSize(retained)*sizeof(TgsBodySim);
    if(previous.handle && prefix)
    {
        const VkBufferCopy copy={0,0,prefix};
        vkCmdCopyBuffer(target,previous.handle,resident.handle,1,&copy);
    }
    if(retained<capacity)
        vkCmdFillBuffer(target,resident.handle,prefix,VkDeviceSize(capacity-retained)*sizeof(TgsBodySim),0);
    order(target);
    exchange.bind(target);
    // Clear the old indices while the previous slot list is still intact.
    // A new layout needs a single full initialization of the inverse map.
    dispatch(target,0,PxMax(retired.size(),previousSlots>1 ? previousSlots-1 : capacity));
    order(target);
    if(seeds.size())
    {
        vkCmdCopyBuffer(target,packet.handle,resident.handle,seeds.size(),seeds.begin());
        order(target);
    }
    dispatch(target,1,slots.size());
    order(target);
    return true;
}

void SceneBodies::download(VkCommandBuffer target,float dt)
{
    if(deviceMotion()) return;
    order(target);
    exchange.bind(target);
    dispatch(target,2,PxMax(staged,reportCount),1.f/dt);
    order(target);
    const VkBufferCopy results={0,0,resultsEnd()+VkDeviceSize(reportCount)*2*sizeof(TgsVector)};
    vkCmdCopyBuffer(target,scratch.handle,packet.handle,1,&results);
    order(target,true);
}

void SceneBodies::finishPublish()
{
    publishedHeaders=slots.size();
    for(const auto& copy:seeds) known[PxU32(copy.dstOffset/sizeof(TgsBodySim))]=Resident;
    if(inserted.size()) inserted.clear();
    retired.clear();
    if(transactional && previous.handle) PxSwap(previous,spare);
    transactional=false;
    previous.destroy(exchange.device);
}

const TgsVector* SceneBodies::acceleration(PxU32 node,PxU32& lastNode) const
{
    const PxU32 index=reportAccelerations && hasBody(node) ? reportMap[node] : PX_MAX_U32;
    const bool activeNode=index<staged;
    const bool present=activeNode || (node==lastNode && index<reportCount);
    lastNode=activeNode ? node : PX_MAX_U32;
    const auto* base=static_cast<const PxU8*>(packet.mapped)+resultsEnd();
    return present ? reinterpret_cast<const TgsVector*>(base)+2*index : NULL;
}
} }
