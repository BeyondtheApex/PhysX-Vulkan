// SPDX-License-Identifier: Apache-2.0
#include "VolumeAnchors.h"
#include "VolumeIsland.h"
#include "VolumeTetPairs.h"
#include "SurfaceLinks.h"
#include "SurfaceVolumeLinks.h"
#include "SurfacePins.h"
#include "NpActor.h"
#include "NpRigidDynamic.h"
#include "foundation/PxUnionCast.h"
#include "NpDeformableVolume.h"
#include "NpFactory.h"
#include "NpScene.h"
#include "PxRigidActor.h"
#include "GuTetrahedronMesh.h"
#include "DyCpuGpuBiasCoefficient.h"

namespace physx { namespace vk {
namespace {
using Type=PxDeformableAttachmentTargetType;
bool invalid(const char* reason)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Vulkan deformable attachment: %s",reason);
    return false;
}
struct Pin
{
    PxU32 indices[4];
    PxVec4 weights,target,prepared;
};
static_assert(sizeof(Pin)==64,"Volume anchor layout");
}

class VolumeAnchor final : public RigidAnchor
{
public:
    struct Entry { PxU32 index; PxVec4 weights; PxVec3 coordinate; };
    PxArray<Entry> points;
    NpDeformableVolume* volume=nullptr;
    PxU32 side=0,edge=PX_MAX_U32;
    bool tetra=false,world=false;
    PxTransform pose=PxTransform(PxIdentity),endpoint=PxTransform(PxIdentity);
    void disconnect() override
    {
        if(!volume) return;
        if(bound()) volume->setWakeCounter(Sc::ScInternalWakeCounterResetValue);
        if(edge!=PX_MAX_U32) volume->vulkan().disconnect(edge);
        edge=PX_MAX_U32;
        volume->vulkan().anchorsDirty=true;
    }
    // Upstream stores static targets in world space and moving targets
    // in the mass frame. Rebind on insertion or updatePose.
    void refresh() override
    {
        if(!volume) return;
        volume->vulkan().anchorsDirty=true;
        if(!rigid || !bound()) return;
        if(auto* body=driver())
        {
            endpoint=body->getBody2Actor();
            if(edge==PX_MAX_U32)
                edge=volume->vulkan().connect(body->getInternalIslandNodeIndex());
        }
        else endpoint=rigid->getGlobalPose();
    }
    void getActors(PxActor*& a,PxActor*& b) const override
    {
        (side?b:a)=volume;
        (side?a:b)=rigid;
    }
    bool writable() const
    {
        if(volume)
        {
            NP_WRITE_CHECK(volume->getNpScene());
            if(volume->isAPIWriteForbidden()) return invalid("Cannot edit an attachment during simulation.");
        }
        if(rigid)
        {
            const auto& actor=NpActor::getFromPxActor(*rigid);
            NP_WRITE_CHECK(actor.getNpScene());
            if(actor.isAPIWriteForbidden()) return invalid("Cannot edit an attachment during simulation.");
        }
        return true;
    }
    Sc::BodyCore* driver() const { return getBodyCore(rigid); }
    bool bound() const
    {
        return volume && volume->getNpScene() && (world || (rigid && NpActor::getFromPxActor(*rigid).getNpScene()==volume->getNpScene() &&
               (!driver() || driver()->getSim())));
    }
    void updatePose(const PxTransform& value) override
    {
        if(!writable()) return;
        if(!value.isValid()) { invalid("Invalid attachment pose."); return; }
        // The SDK removes and recreates a live handle on updatePose.
        if(bound()) volume->setWakeCounter(Sc::ScInternalWakeCounterResetValue);
        pose=value;
        refresh();
    }
    void release() override
    {
        if(!writable()) return;
        disconnect();
        if(rigid) NpActor::getFromPxActor(*rigid).removeConnector(*rigid,NpConnectorType::eAttachment,this,
                                                                 "Missing rigid attachment.");
        if(volume)
        {
            volume->vulkan().anchors.findAndReplaceWithLast(this);
            volume->vulkan().anchorsDirty=true;
        }
        NpFactory::getInstance().untrackVulkanAnchor(this);
        PX_DELETE_THIS;
    }
    bool load(const PxDeformableAttachmentData& data)
    {
        const PxU32 other=1-side,count=data.indices[side].count;
        const auto* mesh=volume->getSimulationMesh();
        if(!count || !data.pose[other].isValid() || !validAttachmentSpan(data.indices[side],count) ||
           !validAttachmentSpan(data.coords[side],tetra?count:0) || !validAttachmentSpan(data.coords[other],count) ||
           data.indices[other].count || 64ull*count>volume->vulkan().ctx.properties.limits.maxStorageBufferRange)
            return invalid("Invalid attachment pose, count, stride or buffer range.");
        pose=data.pose[other];
        for(PxU32 i=0;i<count;++i)
        {
            Entry e={data.indices[side].at(i),tetra?data.coords[side].at(i):PxVec4(1,0,0,0),
                     data.coords[other].at(i).getXYZ()};
            if((mesh && e.index>=(tetra?mesh->getNbTetrahedrons():mesh->getNbVertices())) ||
               !e.weights.isFinite() || !e.coordinate.isFinite()) return invalid("Invalid simulation element or coordinate.");
            if(!points.pushBack(e)) return false;
        }
        return true;
    }
};

PxDeformableAttachment* createVolumeAnchor(const PxDeformableAttachmentData& data)
{
    const auto surface=[](const PxActor* a){ return a && a->getConcreteType()==PxConcreteType::eDEFORMABLE_SURFACE; };
    if(surface(data.actor[0]) && surface(data.actor[1])) return createSurfaceAttachment(data);
    for(PxU32 i=0;i<2;++i)
        if(surface(data.actor[1-i]) && data.actor[i] && data.actor[i]->getConcreteType()==PxConcreteType::eDEFORMABLE_VOLUME)
            return createSurfaceVolumeAttachment(data,i);
    if(surface(data.actor[0]) || surface(data.actor[1])) return createSurfacePin(data);
    if(data.actor[0] && data.actor[1] && data.actor[0]->getConcreteType()==PxConcreteType::eDEFORMABLE_VOLUME &&
       data.actor[1]->getConcreteType()==PxConcreteType::eDEFORMABLE_VOLUME) return createTetAttachment(data);
    const PxU32 a=data.actor[0] && data.actor[0]->getConcreteType()==PxConcreteType::eDEFORMABLE_VOLUME?0:1,b=1-a;
    const bool world=data.type[b]==Type::eWORLD && !data.actor[b];
    const bool supported=data.type[b]==Type::eRIGID && data.actor[b] &&
        (data.actor[b]->getConcreteType()==PxConcreteType::eRIGID_STATIC ||
         data.actor[b]->getConcreteType()==PxConcreteType::eRIGID_DYNAMIC ||
         data.actor[b]->getConcreteType()==PxConcreteType::eARTICULATION_LINK);
    if(!data.actor[a] || data.actor[a]->getConcreteType()!=PxConcreteType::eDEFORMABLE_VOLUME ||
       (data.type[a]!=Type::eVERTEX && data.type[a]!=Type::eTETRAHEDRON) || (!world && !supported))
    {
        invalid("Expected a simulation vertex or tetrahedron and a world, rigid body or articulation link target.");
        return nullptr;
    }
    auto* anchor=PX_NEW(VolumeAnchor)();
    if(!anchor) return nullptr;
    auto& body=*static_cast<NpDeformableVolume*>(data.actor[a]);
    auto* rigid=static_cast<PxRigidActor*>(data.actor[b]);
    anchor->side=a;
    anchor->volume=&body;
    anchor->rigid=rigid;
    anchor->world=world;
    anchor->tetra=data.type[a]==Type::eTETRAHEDRON;
    const auto* rigidScene=rigid?NpActor::getFromPxActor(*rigid).getNpScene():nullptr;
    if(rigidScene && body.getNpScene() && body.getNpScene()!=rigidScene)
    {
        invalid("Attachment endpoints belong to different scenes.");
        PX_DELETE(anchor);
        return nullptr;
    }
    if(!anchor->writable() || !anchor->load(data) || !body.vulkan().anchors.pushBack(anchor))
    {
        PX_DELETE(anchor);
        return nullptr;
    }
    if(rigid) NpActor::getFromPxActor(*rigid).addConnector(NpConnectorType::eAttachment,anchor,"Duplicate rigid attachment.");
    anchor->refresh();
    NpFactory::getInstance().trackVulkanAnchor(anchor);
    return anchor;
}
void bindRigidAnchors(PxRigidActor& endpoint,bool joined)
{
    auto it=NpActor::getFromPxActor(endpoint).getConnectorIterator(NpConnectorType::eAttachment);
    while(auto* base=it.getNext())
    {
        auto* item=static_cast<RigidAnchor*>(base);
        if(joined) item->refresh();
        else item->disconnect();
    }
}
void bindVolumeAnchors(NpDeformableVolume& actor,bool joined)
{
    bindTetAttachments(actor,joined);
    bindSurfaceVolumeLinks(actor,joined);
    for(auto* item:actor.vulkan().anchors) joined?item->refresh():item->disconnect();
}
bool dynamicVolumeAnchors(NpDeformableVolume& actor)
{
    for(auto* item:actor.vulkan().anchors)
        if(item->driver() && item->bound() && !(item->driver()->getFlags()&PxRigidBodyFlag::eKINEMATIC)) return true;
    return false;
}
void orphanRigidAnchors(PxRigidActor& endpoint)
{
    auto& actor=NpActor::getFromPxActor(endpoint);
    RigidAnchor* anchor=nullptr;
    while(actor.getConnectors(NpConnectorType::eAttachment,&anchor,1))
    {
        actor.removeConnector(endpoint,NpConnectorType::eAttachment,anchor,"Missing rigid attachment.");
        anchor->disconnect();
        anchor->rigid=nullptr;
    }
}
void orphanVolumeAnchors(NpDeformableVolume& actor)
{
    orphanTetAttachments(actor);
    orphanSurfaceVolumeLinks(actor);
    auto& items=actor.vulkan().anchors;
    for(auto* item:items) item->volume=nullptr;
    items.clear();
}

void VolumeAnchors::dispatch(VkCommandBuffer target,PxU32 stage,PxU32 iteration)
{
    if(!active()) return;
    const PxU32 count=stage==3?p.drivers:p.count;
    const PxU32 groups=(count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.stage=stage;
    p.iteration=iteration;
    p.row=128*width;
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    const auto sync=[&](){
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
    };
    sync();
    bind(target);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,width,rows,1);
    sync();
}

bool VolumeAnchors::collect(NpDeformableVolume& actor,Counts& counts)
{
    p.count=0;
    for(const auto* item:actor.vulkan().anchors)
    {
        if(!item->bound()) continue;
        const PxU32 n=item->points.size();
        // All active volumes referencing one rigid share its split factor.
        // PxgAttachmentManager counts complete PxNodeIndex values. Two
        // links on the same tree have independent reference counts.
        PxU32& refs=item->driver()?counts.moving[item->rigid]:counts.fixed;
        if(n>PX_MAX_U32-refs || n>PX_MAX_U32-p.count) return false;
        refs+=n;
        p.count+=n;
    }
    return true;
}

void VolumeAnchors::complete(NpDeformableVolume& actor)
{
    actor.vulkan().anchorsDirty=false;
    if(!active())
    {
        pins.destroy(device);
        upload.destroy(device);
    }
}

bool VolumeAnchors::stage(VkCommandBuffer target,NpDeformableVolume& actor,PxU64 total)
{
    const auto& items=actor.vulkan().anchors;
    const PxU64 bytes=PxU64(p.count)*sizeof(Pin);
    if(total>ctx.properties.limits.maxStorageBufferRange) return false;
    if(!pins.handle || pins.size<total)
    {
        Buffer next;
        if(!next.create(ctx,total,false)) return false;
        pins.destroy(device);
        pins=next;
    }
    const auto& mesh=*static_cast<const Gu::TetrahedronMesh*>(actor.getSimulationMesh());
    if(upload.handle && upload.size<bytes) upload.destroy(device);
    if(!upload.handle && !upload.create(ctx,bytes,true)) return false;
    Pin* dst=static_cast<Pin*>(upload.mapped);
    PxU32 index=0;
    for(const auto* item:items)
    {
        if(!item->bound()) continue;
        const PxU32 row=item->driver()?4*p.count+6*index++:0;
        for(const auto& e:item->points)
        {
            if(item->tetra)
            {
                if(e.index>=mesh.getNbTetrahedrons()) return false;
                const void* ids=mesh.getTetrahedrons();
                for(PxU32 k=0;k<4;++k)
                    dst->indices[k]=mesh.has16BitIndices()?static_cast<const PxU16*>(ids)[4*e.index+k]:
                                                           static_cast<const PxU32*>(ids)[4*e.index+k];
            }
            else
            {
                if(e.index>=mesh.getNbVertices()) return false;
                for(PxU32 k=0;k<4;++k) dst->indices[k]=e.index;
            }
            dst->weights=e.weights;
            if(row)
                dst->target=PxVec4(item->endpoint.transformInv(item->pose.transform(e.coordinate)),PxUnionCast<float>(row));
            else
            {
                const PxVec3 x=item->rigid?item->endpoint.transform(e.coordinate):e.coordinate;
                dst->target=PxVec4(item->pose.transform(x),0);
            }
            ++dst;
        }
    }
    const VkBufferCopy region={0,0,bytes};
    vkCmdCopyBuffer(target,upload.handle,pins.handle,1,&region);
    return true;
}

bool VolumeAnchors::prepare(VkCommandBuffer target,NpDeformableVolume& actor,const Buffer& state,const Buffer& work,
                            const VolumeTime& time,const Counts& counts,VolumeIsland* island)
{
    drivers.clear();
    prescribed=false;
    bool dynamic=false;
    if(!active()) return true;
    static_assert(sizeof(Driver)==96,"Volume attachment motion layout");
    for(const auto* item:actor.vulkan().anchors)
    {
        const auto* body=item->driver();
        if(!body || !item->bound()) continue;
        const auto& core=body->getCore();
        const auto* entry=counts.moving.find(item->rigid);
        if(!entry) return false;
        PxU32 flags=PxU32(core.lockFlags),tag=0;
        if(!(core.mFlags&PxRigidBodyFlag::eKINEMATIC))
        {
            const auto id=body->getInternalIslandNodeIndex();
            const auto node=id.index();
            if(!island || node>=island->nodes() || node>=0x80000000u) return false;
            if(id.isArticulation()) tag=id.linkData();
            flags=0x80000000u|node;
            dynamic=true;
        }
        else prescribed=true;
        if(!drivers.pushBack(Driver{core.body2World.p,flags,core.body2World.q,core.linearVelocity,
                                   entry->second,core.angularVelocity,tag,PxVec4(0.f),PxVec4(0.f)})) return false;
    }
    // Dynamic attachments cache the angular Jacobian and three reciprocal
    // responses for reuse across all position and velocity iterations.
    const PxU64 required=PxU64(p.count)*sizeof(Pin)*(dynamic?2:1)+PxU64(drivers.size())*sizeof(Driver);
    if((actor.vulkan().anchorsDirty || pins.size<required) && !stage(target,actor,required)) return false;
    for(PxU32 i=0;i<drivers.size();)
    {
        const PxU32 chunk=PxMin(drivers.size()-i,PxU32(65536/sizeof(Driver)));
        vkCmdUpdateBuffer(target,pins.handle,PxU64(p.count)*sizeof(Pin)+i*sizeof(Driver),chunk*sizeof(Driver),drivers.begin()+i);
        i+=chunk;
    }
    const PxU32 n=actor.getSimulationMesh()->getNbVertices();
    static const PxU32 code[]={
#include "VolumeAnchors.inl"
    };
    if(!pipeline && !create(code,sizeof(code),sizeof(p),4)) return false;
    const Buffer* bindings[]={&state,&work,&pins,island?&island->buffer():&pins};
    updateBindings(bindings,4);
    Dy::BiasCoefficientCollection bias;
    const bool tgs=time.positionIterations!=0;
    const PxU32 steps=tgs?time.positionIterations:1;
    bias.set(true,tgs,steps);
    p={n,p.count,0,0,PxU32(tgs),counts.fixed,time.dt/float(steps),bias.deformableRigidAttachment,0,time.positionIterations,drivers.size(),
       island?island->nodes():0,island?island->slots():0};
    dispatch(target,0);
    return true;
}
} }
