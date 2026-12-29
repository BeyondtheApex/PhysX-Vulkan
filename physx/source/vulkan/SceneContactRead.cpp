// SPDX-License-Identifier: Apache-2.0
#include "NpScene.h"
#include "PxsSimpleIslandManager.h"
#include "ScBodyCore.h"
#include "NpCheck.h"
#include "SceneContactRead.h"
#include "SceneDynamics.h"
#include "RigidPartition.h"
#include "PxsContactManager.h"
#include "PxsVulkanContactCount.h"
#include "PxvGlobals.h"
#include "PxvGeometry.h"
#include "PxContact.h"

namespace physx { namespace vk {
namespace {
struct Params
{
    PxU32 count,groups,width,stage;
    PxU32 base,available,maxPairs,blocks;
    PxU32 includeModified,impulseWord;
};
void barrier(VkCommandBuffer cmd,VkPipelineStageFlags before,VkPipelineStageFlags after)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,before,after,0,1,&b,0,nullptr,0,nullptr);
}
}

bool SceneContactRead::nextFrame(PxU32 count)
{
    if(!wait()) return false;
    dense=nullptr;
    ++revision;
    hasModified=false;
    return jobs.resize(count);
}

// Slots carry either zero or one patch. bindReports checked the compact prefix,
// payload and force extents before publishing the corresponding pointers.
// Only a Direct read or a rejected solve needs explicit per-job offsets.
void SceneContactRead::expandDense()
{
    if(!dense) return;
    const PxU32 pairs=jobs.size();
    for(PxU32 i=0;i<pairs;++i)
    {
        auto& j=jobs[i];
        const auto& m=dense[i];
        if(!m.count)
        {
            // capture() would clear the whole job. Force a fresh owner
            // lookup next frame, including if this slot starts touching.
            j={};
            ownersIntact=false;
            continue;
        }
        j.patches=16*m.patch;
        j.points=16*pairs+4*m.firstPoint;
        j.forces=m.firstPoint;
        j.friction=frictionBase+13*i;
        j.counts=m.count|(1u<<16);
        j.flags=0;
    }
    dense=nullptr;
}

// Capture addresses while the narrow phase binds its host mirrors. Manager
// removal can reorder this table before fetchResults returns. No contact
// payload, force or pair compaction is computed on the host here.
bool SceneContactRead::capture(IG::SimpleIslandManager& islands,const PartitionBucket& bucket,PxU32 index,bool mesh,bool modified,
                               const Buffer& reports,const Buffer& impulses)
{
    Job& j=jobs[index];
    j={};
    const auto& out=bucket.outputs[index];
    if(!out.nbContacts) return !out.nbPatches;
    const PxU32 n=out.nbContacts,k=getVulkanPatchCount(out);
    if(!k || k>n) return false;
    auto address=[](const Buffer& b,const void* ptr,PxU32 bytes,PxU32& word) {
        const size_t offset=size_t(ptr)-size_t(b.mapped);
        if(!ptr || !b.mapped || (offset&3) || offset>b.size || bytes>b.size-offset) return false;
        word=PxU32(offset/4);
        return true;
    };
    if(!address(reports,out.contactPatches,64*k,j.patches) ||
       !address(reports,out.contactPoints,(modified ? 32 : 16)*n,j.points) ||
       !address(mesh || modified ? reports : impulses,out.contactForces,(mesh ? 8 : 4)*n,j.forces) ||
       !address(impulses,out.frictionPatches,52*k,j.friction)) return false;
    const auto& u=bucket.managers[index]->getWorkUnit();
    using U=PxcNpWorkUnitFlag;
    const bool dynamic[]={(u.mFlags&(U::eDYNAMIC_BODY0|U::eARTICULATION_BODY0))!=0,
                          (u.mFlags&(U::eDYNAMIC_BODY1|U::eARTICULATION_BODY1))!=0};
    PxContactModifyPair pair;
    gPxvOffsetTable.fillPairPointers(pair,u.getShapeCore0(),u.getShapeCore1(),u.mRigidCore0,u.mRigidCore1,
                                    dynamic[0],dynamic[1]);
    j.ref0=u.mTransformCache0;
    j.ref1=u.mTransformCache1;
    j.counts=n|(k<<16);
    j.flags=PxU32(modified)|(PxU32(mesh)<<1);
    j.actors[0]=PxU64(size_t(pair.actor[0]));
    j.actors[1]=PxU64(size_t(pair.actor[1]));
    // ShapeInteraction registers the island endpoints in work-unit order.
    // Use only a live edge still owned by this manager. Preserve the full
    // node index, including link bits. Special/unconnected pairs may have
    // no binding and must continue to use the core lookup.
    const auto& graph=islands.getAccurateIslandSim().mCpuData;
    const auto edge=u.mEdgeIndex;
    const bool linked=!(u.mFlags&(U::eARTICULATION_BODY0|U::eARTICULATION_BODY1)) &&
                      PxU64(edge)*2+1<graph.mEdgeNodeIndices.size() &&
                      islands.getContactManager(edge)==bucket.managers[index];
    for(PxU32 side=0;side<2;++side)
    {
        if(!dynamic[side]) j.nodes[side]=PxNodeIndex().getInd();
        else
        {
            const auto id=linked ? graph.mEdgeNodeIndices[2*edge+side] : PxNodeIndex();
            if(id.isValid()) j.nodes[side]=id.getInd();
            else
            {
                const auto* core=side ? u.mRigidCore1 : u.mRigidCore0;
                j.nodes[side]=Sc::BodyCore::getCore(*static_cast<const PxsBodyCore*>(core)).getInternalIslandNodeIndex().getInd();
            }
        }
    }
    hasModified|=modified;
    return true;
}

// The narrow phase has already published touch transitions and contact
// geometry. Clear just the solver writeback after its fence. Use captured
// offsets because manager removal can permute the live output table.
void SceneContactRead::discardImpulses(const Buffer& reports,const Buffer& impulses,const Buffer& modified)
{
    expandDense();
    for(const Job& j:jobs)
    {
        const PxU32 contacts=j.counts&0xffffu,patches=j.counts>>16;
        if(!contacts) continue;
        const Buffer& forces=(j.flags&1)?modified:(j.flags&2)?reports:impulses;
        // Mesh face indices immediately follow the force array.
        PxMemZero(static_cast<PxU32*>(forces.mapped)+j.forces,contacts*sizeof(PxReal));
        PxMemZero(static_cast<PxU32*>(impulses.mapped)+j.friction,patches*sizeof(PxFrictionPatch));
    }
}

bool SceneContactRead::submit(const PxVulkanContactRead& r,const Buffer& reports,const Buffer& impulses,
                              const Buffer& modified,PxU32 impulseWord,SceneReadBatch* batch)
{
    static_assert(sizeof(Job)==64 && offsetof(Job,nodes)==32 && sizeof(Params)==40 &&
                  sizeof(PxContactPatch)==64 && sizeof(PxContact)==16 && sizeof(PxExtendedContact)==32 &&
                  sizeof(PxFrictionPatch)==52 && sizeof(PxVulkanContactHeader)==16 &&
                  sizeof(PxVulkanContactPair)==64 && offsetof(PxVulkanContactPair,nodeIndex0)==32 &&
                  offsetof(PxVulkanContactPair,actor0)==48,"Vulkan contact snapshot ABI");
    const VkDeviceSize limit=queue.ctx.properties.limits.maxStorageBufferRange;
    if(!r.data || r.dataBytes>limit || r.byteOffset>r.dataBytes || (r.byteOffset&15) ||
       r.dataBytes-r.byteOffset<16 || (r.signal && r.signal==r.wait)) return false;
    const PxU32 count=jobs.size(),groups=PxMax(1u,(count+127)/128);
    if(4+16*PxU64(count)+2*groups>limit/4) return false;
    expandDense();
    auto* pass=queue.acquire();
    return pass && pass->record(*this,r,reports,impulses,modified,impulseWord,batch);
}

bool SceneContactRead::Pass::record(const SceneContactRead& state,const PxVulkanContactRead& r,
                                    const Buffer& reports,const Buffer& impulses,const Buffer& modified,PxU32 impulseWord,SceneReadBatch* batch)
{
    const bool edited=cached!=state.revision;
    const PxU32 count=state.jobs.size(),groups=PxMax(1u,(count+127)/128);
    const PxU32 blocks=4+16*count,words=blocks+2*groups;
    if(!pipeline)
    {
        static const PxU32 code[]={
#include "SceneContactRead.inl"
        };
        if(!create(code,sizeof(code),sizeof(Params),4,&alternate)) return false;
    }
    if(!reserve(PxU32(words),0) || !begin()) return false;
    // Keep the immutable job table in report-relative coordinates.
    // A single base word selects the live impulse region for every job.
    if(edited && count) PxMemCopy(static_cast<PxU32*>(packet.mapped)+4,state.jobs.begin(),size_t(count)*sizeof(Job));
    Buffer output;
    output.handle=r.data;
    output.size=r.dataBytes;
    const Buffer* streams[]={&packet,reports.handle ? &reports : &packet,impulses.handle ? &impulses : &packet,&output};
    updateBindings(streams,4);
    const bool emitModified=state.hasModified && r.includeModified;
    if(emitModified)
    {
        streams[1]=&modified;
        updateBindings(streams,4,alternate);
    }
    const PxU32 height=(groups+65534)/65535,width=(groups+height-1)/height;
    Params p={count,groups,width,0,PxU32(r.byteOffset/4),PxU32((r.dataBytes-r.byteOffset)/4),
              r.maxPairs,PxU32(blocks),PxU32(r.includeModified),impulseWord};
    const VkPipelineStageFlags all=VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    const VkPipelineStageFlags compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    barrier(cmd,all,compute);
    bind();
    // Cache the group prefixes until the next collision pass. Stage 1
    // refreshes the header on retries with a different capacity.
    const PxU32 last=emitModified ? 3u : 2u;
    const bool rebuild=edited || (state.hasModified && lastIncludeModified!=r.includeModified);
    for(PxU32 pass=rebuild ? 0u : 1u;pass<=last;pass++)
    {
        if(pass==3) bind(cmd,alternate);
        p.stage=(pass==1 && !rebuild) ? 4 : pass;
        vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        const bool single=pass==1;
        vkCmdDispatch(cmd,single ? 1 : width,single ? 1 : height,1);
        barrier(cmd,compute,pass==last ? all : compute);
    }
    // The submit can complete with a capacity error. Never reuse the
    // previous selection's prefixes if this request changed the mask.
    if(rebuild) cached=0;
    if(batch)
    {
        // A capacity rejection still publishes a header for the consumer.
        if(!submitRead(VK_NULL_HANDLE,VK_NULL_HANDLE,batch) || !wait()) return false;
    }
    else if(!finishRead(r.wait,r.signal)) return false;
    lastIncludeModified=r.includeModified;
    cached=state.revision;
    return true;
}
} }

bool physx::PxCopyVulkanContactData(PxScene& scene,PxVulkanContext& context,const PxVulkanContactRead& request)
{
    auto& np=static_cast<NpScene&>(scene);
    NP_WRITE_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.isAPIWriteForbidden() ||
       !np.vulkanAccessReady()) return false;
    return vk::readContacts(*sc.getDynamicsContext(),context,request);
}
