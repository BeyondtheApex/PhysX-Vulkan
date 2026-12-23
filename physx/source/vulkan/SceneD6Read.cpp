// SPDX-License-Identifier: Apache-2.0
#include "NpScene.h"
#include "NpCheck.h"
#include "SceneD6Read.h"
#include "SceneAccess.h"
#include "SceneDynamics.h"
#include "TgsJointData.h"
#include "TgsContacts.h"

namespace physx { namespace vk {
namespace {
constexpr VkPipelineStageFlags all=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT;
constexpr VkPipelineStageFlags compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr VkPipelineStageFlags transfer=VK_PIPELINE_STAGE_TRANSFER_BIT;
void order(VkCommandBuffer target,VkPipelineStageFlags before,VkPipelineStageFlags after)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(target,before,after,0,1,&b,0,nullptr,0,nullptr);
}
}

bool SceneD6Read::init()
{
    static_assert(sizeof(Params)==52 && sizeof(PxD6JointGPUIndex)==4 &&
                  PxD6JointGPUAPIReadType::eJOINT_FORCE==0 && PxD6JointGPUAPIReadType::eJOINT_TORQUE==1,
                  "D6 gather layout");
    static const PxU32 code[]={
#include "SceneD6Read.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4,&mapSet);
}

bool SceneD6Read::setOwner(PxU32 id,bool live)
{
    // Never edit an outstanding request's upload. Stage changes for the
    // next read, including rebinding a joint without changing its handle.
    if(id>=tags.size())
    {
        if(id==PX_MAX_U32 || (id>=tags.capacity() && !tags.reserve(PxMax(id+1,PxMax(16u,2*tags.capacity())))) ||
           !tags.resize(id+1,0)) return false;
    }
    if(live && ++serial==0) return false;
    tags[id]=live ? serial : 0;
    edited=true;
    return true;
}

bool SceneD6Read::nextFrame()
{
    if(!wait()) return false;
    frame={};
    rebuild=true;
    return true;
}

void SceneD6Read::publish(const JointStream& stream,PxU64 reportBase,float invDt)
{
    // Offsets are uint32 words. Reports are not necessarily float4 aligned.
    frame.d6=stream.d6;
    frame.jobs=stream.joints;
    frame.input=PxU32((PxU64(stream.joints)*sizeof(TgsJointInput)+PxU64(stream.rows)*sizeof(Px1DConstraint))/4);
    frame.reports=PxU32(reportBase);
    frame.invDt=invDt;
}

bool SceneD6Read::submit(const PxVulkanD6Read& r,const Buffer& jobs,const Buffer& reports)
{
    const VkDeviceSize limit=ctx.properties.limits.maxStorageBufferRange;
    const VkDeviceSize words=2+VkDeviceSize(tags.size())*3;
    if(!validRequest(r,limit,true) || words>limit/4 ||
       (frame.d6 && (!jobs.handle || !reports.handle ||
        4*VkDeviceSize(frame.input)+VkDeviceSize(frame.d6)*sizeof(TgsD6Input)>jobs.size ||
        4*VkDeviceSize(frame.reports)+VkDeviceSize(frame.jobs)*32>reports.size))) return false;
    if(!wait() || (!pipeline && !init()) || !reserve(PxU32(words),0) || !begin()) return false;

    Params p=frame;
    p.capacity=tags.size();
    p.count=r.count;
    p.indices=PxU32(r.indexOffset/4);
    auto offset=[](VkDeviceSize bytes) { return bytes==VK_WHOLE_SIZE ? PX_MAX_U32 : PxU32(bytes/4); };
    p.force=offset(r.offsets[0]);
    p.torque=offset(r.offsets[1]);
    p.status=offset(r.statusOffset);
    Buffer indices,data;
    indices.handle=r.indices;
    indices.size=r.indexBytes;
    data.handle=r.data;
    data.size=r.dataBytes;
    if(edited && p.capacity)
        PxMemCopy(static_cast<PxU32*>(packet.mapped)+2,tags.begin(),size_t(p.capacity)*8);
    const bool build=edited || rebuild;
    order(cmd,all,transfer|compute);
    vkCmdFillBuffer(cmd,packet.handle,0,build ? 8 : 4,0);
    if(build && p.capacity)
        vkCmdFillBuffer(cmd,packet.handle,8+VkDeviceSize(p.capacity)*8,VkDeviceSize(p.capacity)*4,0);
    order(cmd,transfer,compute);
    auto dispatch=[&](PxU32 stage,PxU32 count) {
        const PxU32 groups=(count+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
        p.width=width*128;
        p.stage=stage;
        vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(cmd,width,height,1);
        order(cmd,compute,stage==2 ? all : compute);
    };
    if(build && p.d6)
    {
        const Buffer* streams[]={&jobs,&indices,&data,&packet};
        updateBindings(streams,4,mapSet);
        bind(cmd,mapSet);
        dispatch(0,p.d6);
    }
    const Buffer* streams[]={p.d6 ? &reports : &indices,&indices,&data,&packet};
    updateBindings(streams,4);
    bind();
    dispatch(1,p.count);
    dispatch(2,p.count);
    if(!finishRead(r.wait,r.signal)) return false;
    edited=rebuild=false;
    return true;
}
} }

bool physx::PxGetVulkanD6JointData(PxScene& scene,PxVulkanContext& context,const PxVulkanD6Read& request)
{
    auto& np=static_cast<NpScene&>(scene);
    NP_WRITE_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.isAPIWriteForbidden() ||
       np.getSimulationStage()!=Sc::SimulationStage::eCOMPLETE) return false;
    return vk::readD6(*sc.getDynamicsContext(),context,request);
}
