// SPDX-License-Identifier: Apache-2.0
#include "TgsRouting.h"

namespace physx { namespace vk {
bool TgsPartitionPlan::build(const PxU32* counts, PxU32 n, PxU32 limit)
{
    entries = width = 0;
    spans.clear();
    cumulative.clear();
    // PartitionIndexData::mPartitionIndex is uint16. The per-slab limit
    // follows PxSceneDesc::gpuMaxNumPartitions.
    if(!counts || !n || n>65536 || !limit || limit>32 || (limit&(limit-1))) return false;
    PxU64 batchesNeeded = 0;
    for(PxU32 i=0;i<n;++i) batchesNeeded += (PxU64(counts[i])+31)/32;
    if(!batchesNeeded || batchesNeeded>0xffffffffu/192) return false;
    if(!spans.resize(n) || !cumulative.reserve(PxMin(n,limit))) return false;
    width = limit;
    PxU32 batchesSoFar = 0;
    for(PxU32 part=0;part<PxMin(n,limit);++part)
    {
        for(PxU32 k=part;k<n;k+=limit)
        {
            spans[k] = Span{batchesSoFar*32,counts[k]};
            batchesSoFar += (counts[k]+31)/32;
            entries += counts[k];
        }
        cumulative.pushBack(batchesSoFar);
    }
    return true;
}

bool TgsRouting::init()
{
    static_assert(sizeof(Params)==76, "TGS routing constants");
    static const PxU32 code[] = {
#include "TgsRouting.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4);
}

bool TgsRouting::prepare(VkCommandBuffer target, const TgsPartitionPlan& plan, const AverageParams& p,
                         const ContactStream& stream, const Buffer& source, const Buffer& refs,
                         const Buffer& status, PxU32 routeBase)
{
    if(!plan.width || plan.slabs()!=p.slabs || plan.partitions()!=stream.partitions ||
       plan.batches()!=p.averageBase/192) return false;
    for(PxU32 i=0;i<stream.partitions;++i)
        if(plan.ends()[i]!=stream.ends[i]) return false;
    const PxU32 tableBase = routeBase+PxU32(stream.patches(p))*3;
    params = {p.bodies+p.start,p.start,p.slabs,p.averageBase,plan.width,plan.spans.size(),
              Scatter,tableBase,routeBase,0,0,0,1,stream.rows,stream.staticCount,PxU32(stream.staticBase(p)),
              stream.staticWidth,stream.staticJobs(p),PxU32(stream.joints)};
    const Buffer* buffers[] = {&source,&refs,&status,&stream.data};
    updateBindings(buffers,4);
    vkCmdFillBuffer(target,refs.handle,0,VkDeviceSize(p.bodies)*p.slabs*4,0xffffffffu);
    // vkCmdUpdateBuffer copies the data during recording, up to 64 KiB per call.
    static_assert(sizeof(TgsPartitionPlan::Span)==8, "TGS partition span");
    for(PxU32 i=0;i<plan.spans.size();i+=8192)
        vkCmdUpdateBuffer(target,status.handle,VkDeviceSize(tableBase)*4+i*8,
                          PxMin(8192u,plan.spans.size()-i)*8,plan.spans.begin()+i);
    return true;
}

void TgsRouting::dispatch(VkCommandBuffer target, Stage stage, PxU32 first, PxU32 end)
{
    if(first==end) return;
    const PxU32 groups = (end-first+127)/128;
    const PxU32 rows = (groups+65534)/65535;
    const PxU32 width = (groups+rows-1)/rows;
    params.stage = stage;
    params.first = first;
    params.end = end;
    params.rowSize = width*128;
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(target,width,rows,1);
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,1,&barrier,0,NULL,0,NULL);
}

void TgsRouting::record(VkCommandBuffer target, const TgsPartitionPlan& plan)
{
    bind(target);
    dispatch(target,Scatter,0,plan.count()+params.staticCount);
    if(params.staticCount)
    {
        scan(target,params.total-params.start,CountScan,CountPropagate);
        dispatch(target,ScatterStatic,0,plan.count()+params.staticCount);
    }
    // One reverse walk over the combined partitions. The head for a body
    // in a slab doubles as the final scatter table for TgsBodies.
    for(PxU32 i=plan.partitions();i>0;--i)
        dispatch(target,Link,i>1 ? plan.ends()[i-2]*32 : 0,plan.ends()[i-1]*32);
    if(plan.slabs()>1 && plan.width<32)
        dispatch(target,CloseRing,0,plan.batches()*32);
}

void TgsRouting::allocateRows(VkCommandBuffer target)
{
    bind(target);
    const PxU32 count = params.averageBase/192*32+params.staticCount;
    scan(target,count,Scan,Propagate);
    dispatch(target,Finalize,0,count);
}

void TgsRouting::scan(VkCommandBuffer target, PxU32 count, Stage up, Stage down)
{
    // Store each complete group's total in its last lane. The next level
    // scans only those lanes. No auxiliary allocation or device-wide spin.
    params.stride = 1;
    dispatch(target,up,0,count);
    while(count/params.stride>128)
    {
        params.stride *= 128;
        dispatch(target,up,0,count/params.stride);
    }
    while(params.stride>1)
    {
        params.stride /= 128;
        dispatch(target,down,0,count/params.stride);
    }
}
} }
