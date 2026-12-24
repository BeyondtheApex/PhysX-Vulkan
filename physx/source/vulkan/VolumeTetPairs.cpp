// SPDX-License-Identifier: Apache-2.0
#include "VolumeTetPairs.h"
#include "VolumeAnchors.h"
#include "NpDeformableVolume.h"
#include "NpFactory.h"
#include "NpScene.h"
#include "GuTetrahedronMesh.h"
#include <algorithm>

namespace physx { namespace vk {
namespace {
using Type=PxDeformableAttachmentTargetType;
bool invalid(const char* reason)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Vulkan tetrahedron attachment: %s",reason);
    return false;
}
struct Endpoint
{
    PxU32 ids[4];
    PxVec4 weights;
};
struct Pair { Endpoint ends[2]; };
static_assert(sizeof(Pair)==64,"Tetrahedron attachment layout");
void barrier(VkCommandBuffer target)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
}

class VolumeTetAttachment final : public PxDeformableAttachment, public PxUserAllocated
{
public:
    struct Entry { PxU32 id[2]; PxVec4 weights[2]; };
    PxArray<Entry> points;
    NpDeformableVolume* actors[2]={};
    PxU32 edge=PX_MAX_U32;
    bool bound=false;
    VolumeTetAttachment():PxDeformableAttachment(PxConcreteType::eDEFORMABLE_ATTACHMENT,
        PxBaseFlag::eOWNS_MEMORY|PxBaseFlag::eIS_RELEASABLE) {}
    void getActors(PxActor*& a,PxActor*& b) const override { a=actors[0]; b=actors[1]; }
    void updatePose(const PxTransform&) override { invalid("No rigid or world endpoint to update."); }
    bool writable() const
    {
        for(auto* actor:actors) if(actor)
        {
            NP_WRITE_CHECK(actor->getNpScene());
            if(actor->isAPIWriteForbidden()) return invalid("Cannot edit an attachment during simulation.");
        }
        return true;
    }
    void bind(bool joined)
    {
        if(joined==bound || !actors[0] || !actors[1]) return;
        if(joined && (!actors[0]->getNpScene() || actors[0]->getNpScene()!=actors[1]->getNpScene())) return;
        auto& a=actors[0]->vulkan();
        auto& b=actors[1]->vulkan();
        if(&a!=&b)
        {
            if(joined) edge=a.connect(b.node());
            else { a.disconnect(edge); edge=PX_MAX_U32; }
            ++b.tetRevision;
        }
        ++a.tetRevision;
        bound=joined;
        // Sc::DeformableVolumeCore::removeSoftBodyAttachment wakes both ends.
        if(!joined)
            for(auto* item:actors) if(item->getNpScene()) item->setWakeCounter(Sc::ScInternalWakeCounterResetValue);
    }
    void release() override
    {
        if(!writable()) return;
        bind(false);
        if(actors[0]) actors[0]->vulkan().tetAttachments.findAndReplaceWithLast(this);
        if(actors[1] && actors[1]!=actors[0]) actors[1]->vulkan().tetAttachments.findAndReplaceWithLast(this);
        NpFactory::getInstance().untrackVulkanAnchor(this);
        PX_DELETE_THIS;
    }
    bool load(const PxDeformableAttachmentData& data)
    {
        const PxU32 count=data.indices[0].count;
        if(!count || sizeof(Pair)*PxU64(count)>actors[0]->vulkan().ctx.properties.limits.maxStorageBufferRange)
            return invalid("Invalid count or attachment storage range.");
        for(PxU32 j=0;j<2;++j)
            if(data.type[j]!=Type::eTETRAHEDRON || !validAttachmentSpan(data.indices[j],count) ||
               !validAttachmentSpan(data.coords[j],count)) return invalid("Expected matching tetrahedron indices and barycentric coordinates.");
        if(!points.resize(count,Entry{})) return false;
        for(PxU32 j=0;j<2;++j)
        {
            const auto* mesh=actors[j]->getSimulationMesh();
            for(PxU32 i=0;i<count;++i)
            {
                auto& e=points[i];
                e.id[j]=data.indices[j].at(i);
                e.weights[j]=data.coords[j].at(i);
                if(!e.weights[j].isFinite() || (mesh && e.id[j]>=mesh->getNbTetrahedrons()))
                    return invalid("Invalid simulation tetrahedron or barycentric coordinate.");
            }
        }
        return true;
    }
};

PxDeformableAttachment* createTetAttachment(const PxDeformableAttachmentData& data)
{
    auto& a=*static_cast<NpDeformableVolume*>(data.actor[0]);
    auto& b=*static_cast<NpDeformableVolume*>(data.actor[1]);
    if(&a.vulkan().ctx!=&b.vulkan().ctx || (a.getNpScene() && b.getNpScene() && a.getNpScene()!=b.getNpScene()))
    {
        invalid("Endpoints belong to different scenes or devices.");
        return nullptr;
    }
    auto* item=PX_NEW(VolumeTetAttachment)();
    if(!item) return nullptr;
    item->actors[0]=&a;
    item->actors[1]=&b;
    if(!item->writable() || !item->load(data) || !a.vulkan().tetAttachments.pushBack(item))
    {
        PX_DELETE(item);
        return nullptr;
    }
    if(&a!=&b && !b.vulkan().tetAttachments.pushBack(item))
    {
        a.vulkan().tetAttachments.popBack();
        PX_DELETE(item);
        return nullptr;
    }
    item->bind(true);
    NpFactory::getInstance().trackVulkanAnchor(item);
    return item;
}
void bindTetAttachments(NpDeformableVolume& actor,bool joined)
{
    for(auto* item:actor.vulkan().tetAttachments) item->bind(joined);
}
void orphanTetAttachments(NpDeformableVolume& actor)
{
    auto& list=actor.vulkan().tetAttachments;
    for(auto* item:list)
    {
        item->bind(false);
        for(auto& endpoint:item->actors) if(endpoint==&actor) endpoint=nullptr;
    }
    list.clear();
}

bool VolumeTetPairs::stage(VkCommandBuffer target,const Body* bodies,PxU32 count)
{
    struct Item
    {
        PxU32 a,b;
        const VolumeTetAttachment* source;
        bool flip;
    };
    PxArray<Item> items;
    PxU64 total=0;
    batches.clear();
    if(!revisions.resize(count,0)) return false;
    for(PxU32 i=0;i<count;++i)
    {
        auto* actor=bodies[i].actor;
        const auto& state=actor->vulkan();
        revisions[i]=state.tetRevision;
        for(const auto* link:state.tetAttachments)
        {
            if(!link->bound || link->actors[0]!=actor) continue;
            PxU32 j=link->actors[1]->vulkan().batchIndex;
            if(j==PX_MAX_U32) continue;
            if(j>=count || bodies[j].actor!=link->actors[1] ||
               !items.pushBack(Item{PxMin(i,j),PxMax(i,j),link,i>j})) return false;
            total+=link->points.size();
            if(total>ctx.properties.limits.maxStorageBufferRange/sizeof(Pair)) return false;
        }
    }
    if(!total)
    {
        data.destroy(device);
        return true;
    }
    std::sort(items.begin(),items.end(),[](const Item& x,const Item& y) {
        return x.a<y.a || (x.a==y.a && x.b<y.b);
    });
    const PxU64 bytes=total*sizeof(Pair);
    if(data.size<bytes)
    {
        Buffer next;
        if(!next.create(ctx,bytes,false)) return false;
        data.destroy(device);
        data=next;
    }
    if(upload.size<bytes)
    {
        upload.destroy(device);
        if(!upload.create(ctx,bytes,true)) return false;
    }
    auto* dst=static_cast<Pair*>(upload.mapped);
    PxU32 cursor=0;
    for(const auto& item:items)
    {
        if(batches.empty() || batches.back().a!=item.a || batches.back().b!=item.b)
            if(!batches.pushBack(Batch{item.a,item.b,cursor,0})) return false;
        const auto& points=item.source->points;
        for(PxU32 j=0;j<2;++j)
        {
            const auto* mesh=static_cast<const Gu::TetrahedronMesh*>(item.source->actors[j]->getSimulationMesh());
            const auto* ids=mesh->getTetrahedrons();
            for(PxU32 k=0;k<points.size();++k)
            {
                const PxU32 id=points[k].id[j];
                if(id>=mesh->getNbTetrahedrons()) return false;
                auto& end=dst[cursor+k].ends[item.flip?1-j:j];
                end.weights=points[k].weights[j];
                for(PxU32 v=0;v<4;++v)
                    end.ids[v]=mesh->has16BitIndices()?static_cast<const PxU16*>(ids)[4*id+v]:
                                                        static_cast<const PxU32*>(ids)[4*id+v];
            }
        }
        batches.back().count+=points.size();
        cursor+=points.size();
    }
    const VkBufferCopy region={0,0,bytes};
    vkCmdCopyBuffer(target,upload.handle,data.handle,1,&region);
    return true;
}

bool VolumeTetPairs::prepare(VkCommandBuffer target,const Body* bodies,PxU32 count)
{
    if(revisions.size()!=count) dirty=true;
    for(PxU32 i=0;!dirty && i<count;++i)
        if(revisions[i]!=bodies[i].actor->vulkan().tetRevision) dirty=true;
    if(dirty && !stage(target,bodies,count)) return false;
    if(batches.empty()) return true;
    static const PxU32 code[]={
#include "VolumeTetPairs.inl"
    };
    const PxU32 needed=2*batches.size();
    if(!pipeline || sets.size()<needed)
    {
        PxArray<VkDescriptorSet> temp;
        if(!temp.resize(needed,VK_NULL_HANDLE) || !create(code,sizeof(code),sizeof(Push),4,temp.begin(),needed)) return false;
        sets.swap(temp);
    }
    for(PxU32 i=0;i<needed;++i)
    {
        const auto& batch=batches[i/2];
        const auto& a=bodies[(i&1)?batch.b:batch.a];
        const auto& b=bodies[(i&1)?batch.a:batch.b];
        const Buffer* bindings[]={&data,a.next,b.next,a.work};
        updateBindings(bindings,4,sets[i]);
    }
    return true;
}

bool VolumeTetPairs::project(VkCommandBuffer target,const Body* bodies,PxU32 count)
{
    if(batches.empty()) return true;
    barrier(target);
    for(PxU32 i=0;i<2*batches.size();++i)
    {
        const auto& batch=batches[i/2];
        if(batch.a>=count || batch.b>=count) return false;
        const auto& a=bodies[(i&1)?batch.b:batch.a];
        const auto& b=bodies[(i&1)?batch.a:batch.b];
        const PxU32 groups=(batch.count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
        Push p={a.vertices,b.vertices,batch.first,batch.count,128*width,i&1};
        bind(target,sets[i]);
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,width,rows,1);
        barrier(target);
    }
    return true;
}
} }
