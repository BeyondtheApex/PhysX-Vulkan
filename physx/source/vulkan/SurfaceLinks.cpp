// SPDX-License-Identifier: Apache-2.0
#include "SurfaceLinks.h"
#include "SurfaceVolumeLinks.h"
#include "VolumeAnchors.h"
#include "NpDeformableSurface.h"
#include "NpFactory.h"
#include "ScActorSim.h"
#include "NpScene.h"
#include "GuTriangleMesh.h"
#include "geometry/PxTriangleMeshGeometry.h"

namespace physx { namespace vk {
namespace {
using Type=PxDeformableAttachmentTargetType;
bool invalid(const char* reason)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Vulkan surface attachment: %s",reason);
    return false;
}
struct Endpoint
{
    PxU32 ids[4];
    PxVec4 weights;
};
struct Pair { Endpoint ends[2]; };
static_assert(sizeof(Pair)==64,"Surface attachment layout");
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

class SurfaceAttachment final : public PxDeformableAttachment, public PxUserAllocated
{
public:
    struct Entry { PxU32 id[2]; PxVec4 weights[2]; };
    PxArray<Entry> points;
    NpDeformableSurface* actors[2]={};
    PxU32 edge=PX_MAX_U32;
    bool bound=false;
    SurfaceAttachment():PxDeformableAttachment(PxConcreteType::eDEFORMABLE_ATTACHMENT,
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
            ++b.linkRevision;
        }
        ++a.linkRevision;
        bound=joined;
        if(!joined)
            for(auto* item:actors) if(item->getNpScene()) item->setWakeCounter(Sc::ScInternalWakeCounterResetValue);
    }
    void release() override
    {
        if(!writable()) return;
        bind(false);
        if(actors[0]) actors[0]->vulkan().links.findAndReplaceWithLast(this);
        if(actors[1] && actors[1]!=actors[0]) actors[1]->vulkan().links.findAndReplaceWithLast(this);
        NpFactory::getInstance().untrackVulkanAnchor(this);
        PX_DELETE_THIS;
    }
    bool load(const PxDeformableAttachmentData& data)
    {
        const PxU32 count=data.indices[0].count;
        if(!count || sizeof(Pair)*PxU64(count)>actors[0]->vulkan().ctx.properties.limits.maxStorageBufferRange)
            return invalid("Invalid count or attachment storage range.");
        for(PxU32 j=0;j<2;++j)
            if(data.type[j]!=Type::eTRIANGLE || !validAttachmentSpan(data.indices[j],count) ||
               !validAttachmentSpan(data.coords[j],count)) return invalid("Expected matching triangle indices and barycentric coordinates.");
        if(!points.resize(count,Entry{})) return false;
        for(PxU32 j=0;j<2;++j)
        {
            const auto* shape=actors[j]->getShape();
            const auto* mesh=shape?static_cast<const PxTriangleMeshGeometry&>(shape->getGeometry()).triangleMesh:nullptr;
            for(PxU32 i=0;i<count;++i)
            {
                auto& e=points[i];
                e.id[j]=data.indices[j].at(i);
                e.weights[j]=data.coords[j].at(i);
                if(!e.weights[j].isFinite() || (mesh && e.id[j]>=mesh->getNbTriangles()))
                    return invalid("Invalid simulation triangle or barycentric coordinate.");
            }
        }
        return true;
    }
};

PxDeformableAttachment* createSurfaceAttachment(const PxDeformableAttachmentData& data)
{
    auto& a=*static_cast<NpDeformableSurface*>(data.actor[0]);
    auto& b=*static_cast<NpDeformableSurface*>(data.actor[1]);
    if(&a.vulkan().ctx!=&b.vulkan().ctx || (a.getNpScene() && b.getNpScene() && a.getNpScene()!=b.getNpScene()))
    {
        invalid("Endpoints belong to different scenes or devices.");
        return nullptr;
    }
    auto* item=PX_NEW(SurfaceAttachment)();
    if(!item) return nullptr;
    item->actors[0]=&a;
    item->actors[1]=&b;
    if(!item->writable() || !item->load(data) || !a.vulkan().links.pushBack(item))
    {
        PX_DELETE(item);
        return nullptr;
    }
    if(&a!=&b && !b.vulkan().links.pushBack(item))
    {
        a.vulkan().links.popBack();
        PX_DELETE(item);
        return nullptr;
    }
    item->bind(true);
    NpFactory::getInstance().trackVulkanAnchor(item);
    return item;
}
void bindSurfaceAttachments(NpDeformableSurface& actor,bool joined)
{
    bindSurfaceVolumeLinks(actor,joined);
    for(auto* item:actor.vulkan().links) item->bind(joined);
}
void orphanSurfaceAttachments(NpDeformableSurface& actor)
{
    orphanSurfaceVolumeLinks(actor);
    auto& list=actor.vulkan().links;
    for(auto* item:list)
    {
        item->bind(false);
        for(auto& endpoint:item->actors) if(endpoint==&actor) endpoint=nullptr;
    }
    list.clear();
}


bool SurfaceLinks::prepare(VkCommandBuffer target,const Body* bodies,PxU32 count,PxU32 n,float dt,
                           Buffer& state,Buffer& control)
{
    if(!target || !count || !n || !(dt>0) || state.size<48ull*n || control.size<4) return false;
    if(revisions.size()!=count) dirty=true;
    for(PxU32 i=0;i<count;++i)
    {
        auto& v=bodies[i].actor->vulkan();
        v.linkIndex=i;
        if(!dirty && revisions[i]!=v.linkRevision) dirty=true;
    }
    if(dirty)
    {
        PxU64 total=0;
        if(!revisions.resize(count,0)) return false;
        for(PxU32 i=0;i<count;++i)
        {
            const auto* actor=bodies[i].actor;
            revisions[i]=actor->vulkan().linkRevision;
            for(const auto* link:actor->vulkan().links)
                if(link->bound && link->actors[0]==actor && link->actors[1]->vulkan().linkIndex!=PX_MAX_U32) total+=link->points.size();
        }
        if(sizeof(Pair)*total>ctx.properties.limits.maxStorageBufferRange) return false;
        p.count=PxU32(total);
        if(!total) return true;
        const PxU64 bytes=sizeof(Pair)*total;
        if(data.size<bytes)
        {
            data.destroy(device);
            if(!data.create(ctx,bytes,false)) return false;
        }
        if(upload.size<bytes)
        {
            upload.destroy(device);
            if(!upload.create(ctx,bytes,true)) return false;
        }
        auto* rows=static_cast<Pair*>(upload.mapped);
        PxU32 row=0;
        for(PxU32 i=0;i<count;++i)
        {
            auto* actor=bodies[i].actor;
            for(auto* link:actor->vulkan().links)
            {
                if(!link->bound || link->actors[0]!=actor || link->actors[1]->vulkan().linkIndex==PX_MAX_U32) continue;
                for(PxU32 j=0;j<2;++j)
                {
                    auto& end=*link->actors[j];
                    const PxU32 index=end.vulkan().linkIndex;
                    if(index>=count || bodies[index].actor!=&end) return false;
                    const auto& geometry=static_cast<const PxTriangleMeshGeometry&>(end.getShape()->getGeometry());
                    const auto& mesh=*static_cast<const Gu::TriangleMesh*>(geometry.triangleMesh);
                    const auto* remap=static_cast<const PxU32*>(mesh.mGRB_faceRemapInverse);
                    if(!remap || !mesh.mGRB_triIndices) return false;
                    for(PxU32 k=0;k<link->points.size();++k)
                    {
                        const auto& pt=link->points[k];
                        const PxU32 face=pt.id[j];
                        if(face>=mesh.getNbTriangles() || remap[face]>=mesh.getNbTriangles()) return false;
                        Endpoint& endpoint=rows[row+k].ends[j];
                        PxU32* ids=endpoint.ids;
                        Gu::getVertexRefs(remap[face],ids[0],ids[1],ids[2],mesh.mGRB_triIndices,mesh.has16BitIndices());
                        for(PxU32 q=0;q<3;++q) ids[q]+=bodies[index].base;
                        ids[3]=0;
                        endpoint.weights=pt.weights[j];
                    }
                }
                row+=link->points.size();
            }
        }
        const VkBufferCopy move={0,0,bytes};
        vkCmdCopyBuffer(target,upload.handle,data.handle,1,&move);
    }
    if(!active()) return true;
    static const PxU32 code[]={
#include "SurfaceLinks.inl"
    };
    if(!pipeline && !create(code,sizeof(code),sizeof(Push),4)) return false;
    if(delta.size<16ull*n)
    {
        delta.destroy(device);
        if(!delta.create(ctx,16ull*n,false)) return false;
    }
    p.n=n;
    p.dt=dt;
    const Buffer* bindings[]={&state,&data,&delta,&control};
    updateBindings(bindings,4);
    barrier(target);
    vkCmdFillBuffer(target,delta.handle,0,16ull*n,0);
    return true;
}
void SurfaceLinks::dispatch(VkCommandBuffer target,PxU32 stage,PxU32 count)
{
    const PxU32 groups=(count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.stage=stage;
    p.row=width*128;
    barrier(target);
    bind(target);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,width,rows,1);
    barrier(target);
}
void SurfaceLinks::project(VkCommandBuffer target)
{
    dispatch(target,0,p.count);
    dispatch(target,1,p.n);
}
} }
