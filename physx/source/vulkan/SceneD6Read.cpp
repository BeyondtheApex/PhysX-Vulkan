// SPDX-License-Identifier: Apache-2.0
#include "NpScene.h"
#include "NpCheck.h"
#include "SceneD6Read.h"
#include "SceneAccess.h"
#include "SceneDynamics.h"
#include "TgsJointData.h"
#include "TgsContacts.h"
#include "TgsPrepData.h"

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

bool SceneD6Read::Pass::init()
{
    static_assert(sizeof(Params)==60 && sizeof(PxD6JointGPUIndex)==4 &&
                  PxD6JointGPUAPIReadType::eJOINT_FORCE==0 && PxD6JointGPUAPIReadType::eJOINT_TORQUE==1,
                  "D6 gather layout");
    static const PxU32 code[]={
#include "SceneD6Read.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4,extra,3);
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
    ++ownerVersion;
    return true;
}

bool SceneD6Read::nextFrame()
{
    if(!wait()) return false;
    frames[0]=frames[1]={};
    ++frameVersion;
    return true;
}

void SceneD6Read::publish(const JointStream& stream,PxU64 reportBase,float invDt,PxU32 linkLanes)
{
    Params& frame=frames[linkLanes!=0];
    frame.linked=PxU32(linkLanes!=0);
    frame.lanes=linkLanes?linkLanes:stream.joints;
    // Offsets are uint32 words. Reports are not necessarily float4 aligned.
    frame.d6=stream.d6;
    frame.jobs=stream.joints;
    frame.input=PxU32((PxU64(stream.joints)*sizeof(TgsJointInput)+PxU64(stream.rows)*sizeof(Px1DConstraint))/4);
    frame.reports=PxU32(reportBase);
    frame.invDt=invDt;
}

bool SceneD6Read::submit(const PxVulkanD6Read& r,const Buffer& jobs,const Buffer& reports,
                         const Buffer& linkJobs,const Buffer& linkReports,Deferred* deferred)
{
    const VkDeviceSize limit=queue.ctx.properties.limits.maxStorageBufferRange;
    const VkDeviceSize words=2+VkDeviceSize(tags.size())*3;
    if(!validRequest(r,limit,true) || words>limit/4) return false;
    const Buffer* sources[]={&jobs,&linkJobs};
    const Buffer* results[]={&reports,&linkReports};
    const PxU32 streams=frames[1].d6?2u:1u;
    for(PxU32 i=0;i<streams;++i)
    {
        const Params& f=frames[i];
        if(f.d6 && (!sources[i]->handle || !results[i]->handle ||
            4*VkDeviceSize(f.input)+VkDeviceSize(f.d6)*sizeof(TgsD6Input)>sources[i]->size ||
            4*VkDeviceSize(f.reports)+VkDeviceSize(f.lanes)*(i?sizeof(TgsFrictionCache):32)>results[i]->size)) return false;
    }
    auto* pass=queue.acquire();
    if(!pass || !pass->record(*this,r,sources,results,streams,PxU32(words),deferred?&deferred->command:nullptr)) return false;
    if(deferred) deferred->slot=pass;
    return true;
}

bool SceneD6Read::Pass::record(const SceneD6Read& state,const PxVulkanD6Read& r,
                               const Buffer* const* sources,const Buffer* const* results,PxU32 streams,PxU32 words,
                               VkCommandBuffer* deferred)
{
    if((!pipeline && !init()) || !reserve(words,0) || !begin()) return false;
    const bool edited=owners!=state.ownerVersion;

    Params p={};
    const auto request=[&](Params& query) {
        query.capacity=state.tags.size();
        query.count=r.count;
        query.indices=PxU32(r.indexOffset/4);
        auto offset=[](VkDeviceSize bytes) { return bytes==VK_WHOLE_SIZE ? PX_MAX_U32 : PxU32(bytes/4); };
        query.force=offset(r.offsets[0]);
        query.torque=offset(r.offsets[1]);
        query.status=offset(r.statusOffset);
    };
    Buffer indices,data;
    indices.handle=r.indices;
    indices.size=r.indexBytes;
    data.handle=r.data;
    data.size=r.dataBytes;
    if(edited && state.tags.size())
        PxMemCopy(static_cast<PxU32*>(packet.mapped)+2,state.tags.begin(),size_t(state.tags.size())*8);
    const bool build=edited || frame!=state.frameVersion;
    order(cmd,all,transfer|compute);
    vkCmdFillBuffer(cmd,packet.handle,0,build ? 8 : 4,0);
    if(build && state.tags.size())
        vkCmdFillBuffer(cmd,packet.handle,8+VkDeviceSize(state.tags.size())*8,VkDeviceSize(state.tags.size())*4,0);
    order(cmd,transfer,compute);
    auto dispatch=[&](PxU32 stage,PxU32 count) {
        const PxU32 groups=(count+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
        p.width=width*128;
        p.stage=stage;
        vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(cmd,width,height,1);
        order(cmd,compute,stage==2 ? all : compute);
    };
    // Validate every source before either stream writes user memory.
    // The high bit of a map entry selects the link cache stride.
    const VkDescriptorSet readSets[]={set,extra[2]};
    for(PxU32 i=0;i<streams;++i)
    {
        p=state.frames[i];
        p.capacity=state.tags.size();
        if(build && p.d6)
        {
            const Buffer* map[]={sources[i],&indices,&data,&packet};
            updateBindings(map,4,extra[i]);
            bind(cmd,extra[i]);
            dispatch(0,p.d6);
        }
        const Buffer* read[]={p.d6?results[i]:&indices,&indices,&data,&packet};
        updateBindings(read,4,readSets[i]);
    }
    for(PxU32 stage=1;stage<=2;++stage)
        for(PxU32 i=0;i<streams;++i)
        {
            p=state.frames[i];
            request(p);
            bind(cmd,readSets[i]);
            dispatch(stage,p.count);
        }
    if(deferred) return deferRead(*deferred);
    if(!finishRead(r.wait,r.signal)) return false;
    owners=state.ownerVersion;
    frame=state.frameVersion;
    return true;
}
} }

bool physx::PxGetVulkanD6JointData(PxScene& scene,PxVulkanContext& context,const PxVulkanD6Read& request)
{
    auto& np=static_cast<NpScene&>(scene);
    NP_WRITE_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.isAPIWriteForbidden() ||
       !np.vulkanAccessReady()) return false;
    return vk::readD6(*sc.getDynamicsContext(),context,request);
}
