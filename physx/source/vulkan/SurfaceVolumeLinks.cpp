// SPDX-License-Identifier: Apache-2.0
#include "SurfaceVolumeLinks.h"
#include "VolumeAnchors.h"
#include "NpDeformableSurface.h"
#include "NpDeformableVolume.h"
#include "NpFactory.h"
#include "NpScene.h"
#include "ScActorSim.h"
#include "GuTriangleMesh.h"
#include "GuTetrahedronMesh.h"
#include "geometry/PxTriangleMeshGeometry.h"

namespace physx { namespace vk {
namespace {
bool invalid(const char* reason)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Vulkan volume-surface attachment: %s",reason);
    return false;
}
void barrier(VkCommandBuffer target)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
struct Endpoint { PxU32 ids[4]; PxVec4 weights; };
struct Pair { Endpoint volume,surface; };
static_assert(sizeof(Pair)==64,"VolumeTetPairs shader input");
}

class SurfaceVolumeAttachment final : public PxDeformableAttachment, public PxUserAllocated
{
public:
    struct Entry { PxU32 tet,tri; PxVec4 u,v; };
    PxArray<Entry> points;
    NpDeformableVolume* volume;
    NpDeformableSurface* surface;
    PxU32 edge=PX_MAX_U32;
    bool reversed;
    SurfaceVolumeAttachment(NpDeformableVolume& v,NpDeformableSurface& s,bool flip)
        :PxDeformableAttachment(PxConcreteType::eDEFORMABLE_ATTACHMENT,PxBaseFlag::eOWNS_MEMORY|PxBaseFlag::eIS_RELEASABLE),
         volume(&v),surface(&s),reversed(flip) {}
    void getActors(PxActor*& a,PxActor*& b) const override
    {
        a=volume;
        b=surface;
        if(reversed) PxSwap(a,b);
    }
    void updatePose(const PxTransform&) override { invalid("No rigid or world endpoint to update."); }
    bool writable() const
    {
        if(surface) { NP_WRITE_CHECK(surface->getNpScene()); }
        if(volume) { NP_WRITE_CHECK(volume->getNpScene()); }
        if((volume && volume->isAPIWriteForbidden()) || (surface && surface->isAPIWriteForbidden()))
            return invalid("Cannot edit an attachment during simulation.");
        return true;
    }
    void bind(bool joined)
    {
        if(!volume || !surface || joined==(edge!=PX_MAX_U32)) return;
        if(joined)
        {
            if(volume->getNpScene() && volume->getNpScene()==surface->getNpScene())
                edge=volume->vulkan().connect(surface->vulkan().node());
            return;
        }
        volume->vulkan().disconnect(edge);
        edge=PX_MAX_U32;
        if(volume->getNpScene()) volume->setWakeCounter(Sc::ScInternalWakeCounterResetValue);
        if(surface->getNpScene()) surface->setWakeCounter(Sc::ScInternalWakeCounterResetValue);
    }
    void release() override
    {
        if(!writable()) return;
        bind(false);
        if(volume) volume->vulkan().surfaceLinks.findAndReplaceWithLast(this);
        if(surface) surface->vulkan().volumeLinks.findAndReplaceWithLast(this);
        NpFactory::getInstance().untrackVulkanAnchor(this);
        PX_DELETE_THIS;
    }
    bool load(const PxDeformableAttachmentData& d,PxU32 a)
    {
        const PxU32 b=1-a,n=d.indices[a].count;
        using Type=PxDeformableAttachmentTargetType;
        if(!n || sizeof(Pair)*PxU64(n)>volume->vulkan().ctx.properties.limits.maxStorageBufferRange ||
           d.type[a]!=Type::eTETRAHEDRON || d.type[b]!=Type::eTRIANGLE ||
           !validAttachmentSpan(d.indices[a],n) || !validAttachmentSpan(d.indices[b],n) ||
           !validAttachmentSpan(d.coords[a],n) || !validAttachmentSpan(d.coords[b],n))
            return invalid("Expected matching simulation tetrahedra, surface triangles and barycentric coordinates.");
        if(!points.resize(n,Entry{})) return false;
        const auto* tets=volume->getSimulationMesh();
        const auto* shape=surface->getShape();
        const auto* tris=shape?static_cast<const PxTriangleMeshGeometry&>(shape->getGeometry()).triangleMesh:nullptr;
        for(PxU32 i=0;i<n;++i)
        {
            auto& point=points[i];
            point={d.indices[a].at(i),d.indices[b].at(i),d.coords[a].at(i),d.coords[b].at(i)};
            if(!point.u.isFinite() || !point.v.isFinite() || (tets && point.tet>=tets->getNbTetrahedrons()) ||
               (tris && point.tri>=tris->getNbTriangles())) return invalid("Invalid element or coordinate.");
            point.v.w=0.f;
        }
        return true;
    }
};

PxDeformableAttachment* createSurfaceVolumeAttachment(const PxDeformableAttachmentData& data,PxU32 a)
{
    auto& v=*static_cast<NpDeformableVolume*>(data.actor[a]);
    auto& s=*static_cast<NpDeformableSurface*>(data.actor[1-a]);
    if(&v.vulkan().ctx!=&s.vulkan().ctx || (v.getNpScene() && s.getNpScene() && v.getNpScene()!=s.getNpScene()))
    {
        invalid("Endpoints belong to different scenes or devices.");
        return nullptr;
    }
    auto* link=PX_NEW(SurfaceVolumeAttachment)(v,s,a!=0);
    if(!link) return nullptr;
    if(!link->writable() || !link->load(data,a) || !v.vulkan().surfaceLinks.pushBack(link))
    {
        PX_DELETE(link);
        return nullptr;
    }
    if(!s.vulkan().volumeLinks.pushBack(link))
    {
        v.vulkan().surfaceLinks.popBack();
        PX_DELETE(link);
        return nullptr;
    }
    link->bind(true);
    NpFactory::getInstance().trackVulkanAnchor(link);
    return link;
}
void bindSurfaceVolumeLinks(NpDeformableSurface& actor,bool joined)
{
    for(auto* item:actor.vulkan().volumeLinks) item->bind(joined);
}
void bindSurfaceVolumeLinks(NpDeformableVolume& actor,bool joined)
{
    for(auto* item:actor.vulkan().surfaceLinks) item->bind(joined);
}
void orphanSurfaceVolumeLinks(NpDeformableSurface& actor)
{
    auto& list=actor.vulkan().volumeLinks;
    for(auto* item:list) { item->bind(false); item->surface=nullptr; }
    list.clear();
}
void orphanSurfaceVolumeLinks(NpDeformableVolume& actor)
{
    auto& list=actor.vulkan().surfaceLinks;
    for(auto* item:list) { item->bind(false); item->volume=nullptr; }
    list.clear();
}

bool SurfaceVolumeLinks::prepare(VkCommandBuffer target,const SurfaceLinks::Body* ss,PxU32 ns,PxU32 n,
                                 float dt,Buffer& state,Buffer& status,const VolumePairs::Body* vv,PxU32 nv)
{
    batches.clear();
    PxU64 total=0;
    for(PxU32 i=0;i<nv;++i)
    {
        const PxU32 first=PxU32(total);
        for(const auto* item:vv[i].actor->vulkan().surfaceLinks)
            if(item->edge!=PX_MAX_U32 && item->surface->vulkan().linkIndex!=PX_MAX_U32) total+=item->points.size();
        if(total>ctx.properties.limits.maxStorageBufferRange/sizeof(Pair)) return false;
        if(total>first && !batches.pushBack(Batch{i,first,PxU32(total)-first})) return false;
    }
    if(!total) return true;
    const PxU64 bytes=total*sizeof(Pair),scratch=16ull*(1+2ull*n);
    if(data.size<bytes)
    {
        data.destroy(device);
        if(!data.create(ctx,bytes,true)) return false;
    }
    if(delta.size<scratch)
    {
        delta.destroy(device);
        if(!delta.create(ctx,scratch,false)) return false;
    }
    // As in PxgSimulationController::addClothAttachment the tetrahedron
    // already indexes the simulation mesh. Remap only the BV4 triangle.
    auto* rows=static_cast<Pair*>(data.mapped);
    for(const auto& batch:batches)
    {
        PxU32 row=batch.first;
        auto& actor=*vv[batch.volume].actor;
        const auto& mesh=*static_cast<const Gu::TetrahedronMesh*>(actor.getSimulationMesh());
        const auto* tet=mesh.getTetrahedrons();
        for(const auto* item:actor.vulkan().surfaceLinks)
        {
            if(item->edge==PX_MAX_U32) continue;
            const PxU32 j=item->surface->vulkan().linkIndex;
            if(j==PX_MAX_U32) continue;
            if(j>=ns || ss[j].actor!=item->surface) return false;
            const auto& g=static_cast<const PxTriangleMeshGeometry&>(item->surface->getShape()->getGeometry());
            const auto* tri=static_cast<const Gu::TriangleMesh*>(g.triangleMesh);
            const auto* remap=static_cast<const PxU32*>(tri->mGRB_faceRemapInverse);
            if(!remap || !tri->mGRB_triIndices || !tet) return false;
            for(const auto& point:item->points)
            {
                if(point.tet>=mesh.getNbTetrahedrons() || point.tri>=tri->getNbTriangles() ||
                   remap[point.tri]>=tri->getNbTriangles()) return false;
                Pair& pair=rows[row++];
                for(PxU32 k=0;k<4;++k)
                    pair.volume.ids[k]=mesh.has16BitIndices()?static_cast<const PxU16*>(tet)[4*point.tet+k]:
                                                               static_cast<const PxU32*>(tet)[4*point.tet+k];
                pair.volume.weights=point.u;
                auto* ids=pair.surface.ids;
                Gu::getVertexRefs(remap[point.tri],ids[0],ids[1],ids[2],tri->mGRB_triIndices,tri->has16BitIndices());
                for(PxU32 k=0;k<3;++k) ids[k]+=ss[j].base;
                // The fourth endpoint duplicates a finite, valid position
                // with zero weight. The scatter kernel skips zero mass.
                ids[3]=ids[0];
                pair.surface.weights=point.v;
            }
        }
    }
    static const PxU32 projectCode[]={
#include "VolumeTetPairs.inl"
    };
    static const PxU32 applyCode[]={
#include "SurfaceLinks.inl"
    };
    const PxU32 needed=2*batches.size();
    if(sets.size()<needed)
    {
        PxArray<VkDescriptorSet> temp;
        if(!temp.resize(needed,VK_NULL_HANDLE) || !create(projectCode,sizeof(projectCode),sizeof(Push),4,temp.begin(),needed))
            return false;
        sets.swap(temp);
    }
    for(PxU32 i=0;i<needed;i+=2)
    {
        const auto& body=vv[batches[i/2].volume];
        const Buffer* volume[]={&data,body.next,&state,body.work};
        const Buffer* surface[]={&data,&state,body.next,&delta};
        updateBindings(volume,4,sets[i]);
        updateBindings(surface,4,sets[i+1]);
    }
    if(!finish.pipeline && !finish.create(applyCode,sizeof(applyCode),sizeof(Apply),4)) return false;
    apply={n,0,0,2,dt};
    const Buffer* bindings[]={&state,&data,&delta,&status};
    finish.updateBindings(bindings,4);
    barrier(target);
    vkCmdFillBuffer(target,delta.handle,0,scratch,0);
    barrier(target);
    return true;
}

void SurfaceVolumeLinks::project(VkCommandBuffer target,const VolumePairs::Body* vv)
{
    barrier(target);
    for(PxU32 i=0;i<2*batches.size();++i)
    {
        const auto& batch=batches[i/2];
        const auto& body=vv[batch.volume];
        const PxU32 groups=(batch.count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
        Push params={body.vertices,apply.n,batch.first,batch.count,width*128,i&1};
        if(i&1) PxSwap(params.n,params.other);
        bind(target,sets[i]);
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(target,width,rows,1);
        barrier(target);
    }
    const PxU32 groups=(apply.n+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    apply.row=128*width;
    finish.bind(target);
    vkCmdPushConstants(target,finish.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(apply),&apply);
    vkCmdDispatch(target,width,rows,1);
    barrier(target);
}
} }
