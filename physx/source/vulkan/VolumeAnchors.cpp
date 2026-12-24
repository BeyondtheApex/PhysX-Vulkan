// SPDX-License-Identifier: Apache-2.0
#include "VolumeAnchors.h"
#include "NpActor.h"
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
template<class T>
bool validSpan(const PxTypedBoundedData<T>& a,PxU32 count)
{
    const PxU32 stride=a.stride?a.stride:sizeof(T);
    return a.count==count && (!count || (a.data && stride>=sizeof(T) && stride%alignof(T)==0 &&
           reinterpret_cast<size_t>(a.data)%alignof(T)==0 && (count-1)<=PX_MAX_U32/stride));
}
struct Pin
{
    PxU32 indices[4];
    PxVec4 weights,target,prepared;
};
static_assert(sizeof(Pin)==64,"Volume anchor layout");
}

class VolumeAnchor final : public PxDeformableAttachment, public PxUserAllocated
{
public:
    struct Entry { PxU32 index; PxVec4 weights; PxVec3 coordinate; };
    PxArray<Entry> points;
    NpDeformableVolume* volume=nullptr;
    PxRigidActor* rigid=nullptr;
    PxU32 side=0;
    bool tetra=false,world=false;
    PxTransform pose=PxTransform(PxIdentity),endpoint=PxTransform(PxIdentity);
    // Upstream resolves a static actor's frame on insertion and updatePose.
    // Moving the actor alone does not rebind an existing attachment.
    void refresh()
    {
        if(!volume) return;
        volume->vulkan().anchorsDirty=true;
        if(rigid && bound()) endpoint=rigid->getGlobalPose();
    }
    VolumeAnchor():PxDeformableAttachment(PxConcreteType::eDEFORMABLE_ATTACHMENT,
        PxBaseFlag::eOWNS_MEMORY|PxBaseFlag::eIS_RELEASABLE) {}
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
    bool bound() const
    {
        return volume && volume->getNpScene() && (world || (rigid && NpActor::getFromPxActor(*rigid).getNpScene()==volume->getNpScene()));
    }
    void updatePose(const PxTransform& value) override
    {
        if(!writable()) return;
        if(!value.isValid()) { invalid("Invalid attachment pose."); return; }
        pose=value;
        refresh();
    }
    void release() override
    {
        if(!writable()) return;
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
        if(!count || !data.pose[other].isValid() || !validSpan(data.indices[side],count) ||
           !validSpan(data.coords[side],tetra?count:0) || !validSpan(data.coords[other],count) ||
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
    const PxU32 a=data.actor[0] && data.actor[0]->getConcreteType()==PxConcreteType::eDEFORMABLE_VOLUME?0:1,b=1-a;
    const bool world=data.type[b]==Type::eWORLD && !data.actor[b];
    const bool fixed=data.type[b]==Type::eRIGID && data.actor[b] &&
                     data.actor[b]->getConcreteType()==PxConcreteType::eRIGID_STATIC;
    if(!data.actor[a] || data.actor[a]->getConcreteType()!=PxConcreteType::eDEFORMABLE_VOLUME ||
       (data.type[a]!=Type::eVERTEX && data.type[a]!=Type::eTETRAHEDRON) || (!world && !fixed))
    {
        invalid("Expected a simulation vertex or tetrahedron and a world or static rigid target.");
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
    if(rigid && body.getNpScene() && NpActor::getFromPxActor(*rigid).getNpScene() && !anchor->bound())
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
        auto* item=static_cast<VolumeAnchor*>(base);
        if(joined) item->refresh();
        else if(item->volume) item->volume->vulkan().anchorsDirty=true;
    }
}
void bindVolumeAnchors(NpDeformableVolume& actor)
{
    for(auto* item:actor.vulkan().anchors) item->refresh();
}
void orphanRigidAnchors(PxRigidActor& endpoint)
{
    if(endpoint.getConcreteType()!=PxConcreteType::eRIGID_STATIC) return;
    auto& actor=NpActor::getFromPxActor(endpoint);
    VolumeAnchor* anchor=nullptr;
    while(actor.getConnectors(NpConnectorType::eAttachment,&anchor,1))
    {
        actor.removeConnector(endpoint,NpConnectorType::eAttachment,anchor,"Missing rigid attachment.");
        anchor->rigid=nullptr;
        anchor->refresh();
    }
}
void orphanVolumeAnchors(NpDeformableVolume& actor)
{
    auto& items=actor.vulkan().anchors;
    for(auto* item:items) item->volume=nullptr;
    items.clear();
}

void VolumeAnchors::dispatch(VkCommandBuffer target,PxU32 stage)
{
    if(!active()) return;
    const PxU32 groups=(p.count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.stage=stage;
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

PxU64 VolumeAnchors::collect(NpDeformableVolume& actor)
{
    PxU64 count=0;
    for(const auto* item:actor.vulkan().anchors) if(item->bound()) count+=item->points.size();
    p.count=PxU32(count);
    return count;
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

bool VolumeAnchors::stage(VkCommandBuffer target,NpDeformableVolume& actor)
{
    const auto& items=actor.vulkan().anchors;
    const PxU64 bytes=PxU64(p.count)*sizeof(Pin);
    if(bytes>ctx.properties.limits.maxStorageBufferRange) return false;
    if(!pins.handle || pins.size<bytes)
    {
        Buffer next;
        if(!next.create(ctx,bytes,false)) return false;
        pins.destroy(device);
        pins=next;
    }
    const auto& mesh=*static_cast<const Gu::TetrahedronMesh*>(actor.getSimulationMesh());
    if(upload.handle && upload.size<bytes) upload.destroy(device);
    if(!upload.handle && !upload.create(ctx,bytes,true)) return false;
    Pin* dst=static_cast<Pin*>(upload.mapped);
    for(const auto* item:items)
    {
        if(!item->bound()) continue;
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
            const PxVec3 x=item->rigid?item->endpoint.transform(e.coordinate):e.coordinate;
            dst->target=PxVec4(item->pose.transform(x),0);
            ++dst;
        }
    }
    const VkBufferCopy region={0,0,bytes};
    vkCmdCopyBuffer(target,upload.handle,pins.handle,1,&region);
    return true;
}

bool VolumeAnchors::prepare(VkCommandBuffer target,NpDeformableVolume& actor,const Buffer& state,const Buffer& work,
                            const VolumeTime& time,PxU32 refs)
{
    if(!active()) return true;
    if((actor.vulkan().anchorsDirty || !pins.handle) && !stage(target,actor)) return false;
    const PxU32 n=actor.getSimulationMesh()->getNbVertices();
    static const PxU32 code[]={
#include "VolumeAnchors.inl"
    };
    if(!pipeline && !create(code,sizeof(code),sizeof(p),3)) return false;
    const Buffer* bindings[]={&state,&work,&pins};
    updateBindings(bindings,3);
    Dy::BiasCoefficientCollection bias;
    const bool tgs=time.positionIterations!=0;
    const PxU32 steps=tgs?time.positionIterations:1;
    bias.set(true,tgs,steps);
    p={n,p.count,0,0,PxU32(tgs),refs,time.dt/float(steps),bias.deformableRigidAttachment};
    dispatch(target,0);
    return true;
}
} }
