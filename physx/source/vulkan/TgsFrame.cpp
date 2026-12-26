// SPDX-License-Identifier: Apache-2.0
#include "TgsFrame.h"

namespace physx { namespace vk {
bool TgsFrame::init()
{
    static_assert(sizeof(Params)==64,"TGS frame constants");
    static const PxU32 preCode[] = {
#include "TgsPre.inl"
    };
    static const PxU32 postCode[] = {
#include "TgsPost.inl"
    };
    return pre.create(preCode,sizeof(preCode),sizeof(Params),4) &&
           post.create(postCode,sizeof(postCode),sizeof(Params),4);
}

bool TgsFrame::prepare(const FrameStream& frame,const AverageParams& p,const Buffer& velocities,
                       const Buffer& bodies,const Buffer& status,TgsVector gravity,PxU32 frameStatus)
{
    const PxU32 total=p.start+p.bodies;
    if(!p.bodies || frame.capacity<total-1 || frame.scene.size<FrameStream::bytes(frame.capacity,total) ||
       frame.frames.size<VkDeviceSize(total)*sizeof(TgsPrepBody) || !PxIsFinite(frame.dt) || frame.dt<=0)
        return false;
    directState=frame.directState ? frame.directState->handle : VK_NULL_HANDLE;
    compactNodes=frame.compactNodes;
    freePgs=frame.freePgs;
    retainedMap=frame.retainedMap;
    if(retainedMap && (!compactNodes || !frame.islandCounts || directState || p.start!=1)) return false;
    solverStatus=status.handle;
    gravity.w=frame.dt;
    params={total,p.start,frame.capacity,p.outputBase,0,0,PxU32(frame.substepForces),PxU32(frame.stabilization),
            gravity,frameStatus,PxU32(frame.islandCounts),frame.reportAccelerations ? 1.f/frame.dt : 0.f,PxU32(frame.pgs)};
    const Buffer* input[]={&frame.scene,&bodies,&frame.frames,&status};
    const Buffer* output[]={&frame.scene,&bodies,&velocities,&status};
    pre.updateBindings(input,4);
    post.updateBindings(output,4);
    return true;
}

void TgsFrame::dispatch(VkCommandBuffer cmd,ComputePass& pass,PxU32 stage,PxU32 count)
{
    const PxU32 groups=(count+127)/128;
    const PxU32 rows=(groups+65534)/65535;
    const PxU32 width=(groups+rows-1)/rows;
    params.rowSize=width*128;
    params.stage=stage;
    vkCmdPushConstants(cmd,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(cmd,width,rows,1);
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,1,&barrier,0,NULL,0,NULL);
}

void TgsFrame::gather(VkCommandBuffer cmd)
{
    pre.bind(cmd);
    if(!compactNodes) dispatch(cmd,pre,0,params.capacity);
    dispatch(cmd,pre,retainedMap ? 6u : 1u,params.total);
    if(freePgs) return; // Integrate consumes the validated scene directly.
    if(compactNodes) dispatch(cmd,pre,4,params.total);
    else dispatch(cmd,pre,2,params.accelerationInvDt!=0 ? PxMax(params.total,params.capacity) : params.total);
}

void TgsFrame::integrate(VkCommandBuffer cmd)
{
    post.bind(cmd);
    dispatch(cmd,post,freePgs ? 5u : 3u,params.total-params.start);
    if(directState)
    {
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&barrier,0,NULL,0,NULL);
        const VkBufferCopy word={0,0,sizeof(PxU32)};
        vkCmdCopyBuffer(cmd,solverStatus,directState,1,&word);
    }
}
} }
