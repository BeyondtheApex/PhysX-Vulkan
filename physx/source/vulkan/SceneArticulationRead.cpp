// SPDX-License-Identifier: Apache-2.0
#include "NpScene.h"
#include "NpCheck.h"
#include "SceneArticulations.h"
#include "SceneDynamics.h"
#include "ScArticulationSim.h"
#include "ScArticulationCore.h"
#include "ScBodySim.h"
#include "DyArticulationTendon.h"
#include "DyArticulationJointCore.h"
#include "PxArticulationTendonData.h"
#include <cstring>

namespace physx { namespace vk {
namespace a=articulation;
using ReadType=PxArticulationGPUAPIReadType;

bool SceneArticulationReadSlot::init()
{
    static_assert(sizeof(Params)==52 && sizeof(PxTransform)==28 && sizeof(PxVec3)==12 &&
                  sizeof(PxGpuFixedTendonData)==32 && sizeof(PxGpuTendonJointCoefficientData)==16 &&
                  sizeof(PxGpuSpatialTendonData)==16 && sizeof(PxGpuTendonAttachmentData)==32 &&
                  ReadType::eSPATIAL_TENDON_ATTACHMENT==18,"Articulation read ABI");
    static const PxU32 code[]={
#include "SceneArticulationRead.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4);
}

// Stable scene IDs outlive the active island order. A recycled slot must
// never refer to the previous owner's results, even if its address is reused.
bool SceneArticulationRead::track(Sc::ArticulationSim& owner,bool added)
{
    auto& id=owner.getCore().getCore().gpuRemapIndex;
    if(!added)
    {
        if(id>=objects.size() || objects[id].owner!=&owner) return false;
        if(!mass.empty() || !frames.empty() || !joints.empty())
        {
            auto& d=owner.getArticulationData();
            for(PxU32 j=0;j<d.getLinkCount();++j)
            {
                const auto* c=d.getLink(j).bodyCore;
                mass.discard(c);
                frames.discard(c);
                joints.discard(c);
            }
        }
        objects[id]={nullptr,freeHead,false};
        freeHead=id;
        id=PX_MAX_U32;
        return true;
    }
    if(freeHead!=PX_MAX_U32)
    {
        id=freeHead;
        freeHead=objects[id].slot;
    }
    else
    {
        const PxU32 n=objects.size();
        if(n==PX_MAX_U32 || !objects.resize(n+1)) return false;
        id=n;
    }
    objects[id]={&owner,PX_MAX_U32,false};
    objects[id].inserted=generation;
    auto& d=owner.getArticulationData();
    limits.maxDofs=PxMax(limits.maxDofs,d.getDofs());
    limits.maxLinks=PxMax(limits.maxLinks,d.getLinkCount());
    limits.maxFixedTendons=PxMax(limits.maxFixedTendons,d.getFixedTendonCount());
    limits.maxSpatialTendons=PxMax(limits.maxSpatialTendons,d.getSpatialTendonCount());
    for(PxU32 i=0;i<d.getFixedTendonCount();++i)
        limits.maxFixedTendonJoints=PxMax(limits.maxFixedTendonJoints,d.getFixedTendon(i)->getNumJoints());
    for(PxU32 i=0;i<d.getSpatialTendonCount();++i)
        limits.maxSpatialTendonAttachments=PxMax(limits.maxSpatialTendonAttachments,d.getSpatialTendon(i)->getNumAttachments());
    return true;
}

void SceneArticulationRead::rememberMass(Sc::ArticulationSim& owner,const PxsBodyCore& core)
{
    const PxU32 id=owner.getCore().getCore().gpuRemapIndex;
    // A newly registered tree has no uploaded link properties yet.
    if(id<objects.size() && objects[id].owner==&owner && objects[id].inserted!=generation)
        mass.remember(&core,core.inverseMass,core.inverseInertia);
}

// A link's mass frame and its adjacent joint poses can change together
// or independently. Preserve each until a successful scene upload.
void SceneArticulationRead::rememberFrame(Sc::ArticulationSim& owner,const PxsBodyCore& core)
{
    const PxU32 id=owner.getCore().getCore().gpuRemapIndex;
    if(id<objects.size() && objects[id].owner==&owner && objects[id].inserted!=generation)
        frames.remember(&core,{core.getBody2Actor(),core.body2World});
}

void SceneArticulationRead::rememberJoint(Sc::ArticulationSim& owner,const PxsBodyCore& core,
                                          const Dy::ArticulationJointCore& joint)
{
    const PxU32 id=owner.getCore().getCore().gpuRemapIndex;
    if(id<objects.size() && objects[id].owner==&owner && objects[id].inserted!=generation)
    {
        // Inverse dynamics addresses limits by local DOF (at most three).
        const auto* v=joint.maxJointVelocity;
        joints.remember(&core,{joint.parentPose,joint.childPose,{v[0],v[1],v[2]}});
    }
}

// A validated Direct pose changes the uploaded world frame immediately.
// Keep the SDK mirror in its edited local frame for the next scene step.
PxTransform SceneArticulationRead::publishWorld(const PxsBodyCore& core,const PxTransform& world)
{
    auto* frame=frames.editable(&core);
    if(!frame) return world;
    frame->world=world;
    return world*frame->local.getInverse()*core.getBody2Actor();
}

void SceneArticulationRead::publish(Sc::ArticulationSim& owner,PxU32 slot)
{
    const PxU32 id=owner.getCore().getCore().gpuRemapIndex;
    PX_ASSERT(id<objects.size() && objects[id].owner==&owner);
    objects[id].slot=slot;
    objects[id].published=true;
    objects[id].fixedBase=owner.getCore().getCore().flags.isSet(PxArticulationFlag::eFIX_BASE);
}

bool SceneArticulationRead::nextFrame()
{
    if(!wait()) return false;
    for(auto& e:objects) if(e.owner) e.slot=PX_MAX_U32;
    return true;
}

// Packet layout: status, sparse ID -> table, then length-prefixed tables
// of source word offsets. Tendon children have a table per parent. Bit 31
// selects raw SDK input for an edit, a sleeping tree or a new insertion.
// No application indices or user output are mapped by the SDK.
bool SceneArticulationReadSlot::snapshot(const SceneArticulations& sc,Params& p,const Buffer*& resident)
{
    using S=SceneArticulations;
    const PxU32 limit=ctx.properties.limits.maxStorageBufferRange/4;
    if(p.capacity>=limit || !reserve(1+p.capacity,0)) return false;
    PxU32 used=1+p.capacity;
    auto* words=static_cast<PxU32*>(packet.mapped);
    PxMemZero(words,size_t(used)*4);
    auto alloc=[&](PxU32 n,PxU32& at)
    {
        if(n>limit-used || !reserve(used+n,used)) return false;
        words=static_cast<PxU32*>(packet.mapped);
        at=used;
        used+=n;
        return true;
    };
    auto source=[&](PxU32 dest,const void* raw,PxU32 n,const void* shadow,PxU32 offset)
    {
        if(shadow && !std::memcmp(raw,shadow,n*4)) words[dest]=offset;
        else
        {
            PxU32 at;
            if(!alloc(n,at)) return false;
            PxMemCopy(words+at,raw,n*4);
            words[dest]=0x80000000u|at;
        }
        return true;
    };

    const auto& frames=sc.reader.frames;
    const PxU32 t=p.type,nt=sc.owners.size();
    const auto slot=t<3?S::Scratch:t==3?S::MotionData:t<6 || t>=15?S::Joints:S::State;
    const PxU32 controls=sc.links*(sizeof(a::Frame)/4);
    const PxU32 ranges=controls+sc.dofs*(sizeof(a::Control)/4)+(sc.mimics?nt*4+sc.mimics*8:0);
    const PxU32 springs=ranges+nt*4;
    p.attachments=springs+sc.tendons*8;
    p.bank=PxU32(sc.uploads[S::State].size/4);
    for(PxU32 id=0;id<p.capacity;++id)
    {
        const auto& e=sc.reader.objects[id];
        if(!e.owner) continue;
        auto& d=e.owner->getArticulationData();
        const bool active=!sc.reader.state && e.slot!=PX_MAX_U32;
        const PxU8 *input=nullptr,*output=nullptr;
        a::Tree tree={};
        if(active)
        {
            if(e.slot>=nt || sc.owners[e.slot]!=e.owner) return false;
            resident=&sc.buffers[slot];
            const auto* base=static_cast<const PxU8*>(sc.buffers[S::Upload].mapped);
            tree=reinterpret_cast<const a::Tree*>(base+sc.uploads[S::Trees].srcOffset)[e.slot];
            if(tree.count!=d.getLinkCount() || tree.dofs!=d.getDofs()) return false;
            if(slot!=S::Scratch) input=base+sc.uploads[slot].srcOffset;
            output=static_cast<const PxU8*>(sc.buffers[S::Download].mapped)+16;
        }
        const PxU32 n=t<6?d.getDofs():t<9?1:t<15?d.getLinkCount():
                      t<=16?d.getFixedTendonCount():d.getSpatialTendonCount();
        PxU32 table;
        if(PxU64(n)*PxMax(p.nested,1u)>p.span || n>=limit || !alloc(1+n,table)) return false;
        words[id+1]=table;
        words[table]=n;
        if(sc.reader.state && e.published && t<15)
        {
            resident=sc.reader.state;
            p.bank=8;
            if(t<6)
            {
                const PxU32 at=4*(e.deviceBase+12*d.getLinkCount());
                constexpr PxU32 fields[]={3,1,0,4,6,5};
                for(PxU32 j=0;j<n;++j) words[table+1+j]=at+8*j+fields[t];
            }
            else
            {
                constexpr PxU32 rows[]={2,5,4,2,5,4,7,6,8};
                for(PxU32 j=0;j<n;++j) words[table+1+j]=4*(e.deviceBase+12*j+rows[t-6]);
            }
            continue;
        }
        if(t<6)
        {
            const float* fields[]={d.getJointPositions(),d.getJointVelocities(),d.getJointAccelerations(),
                                   d.getJointForces(),d.getJointTargetVelocities(),d.getJointTargetPositions()};
            const PxU32 start=active && t<3 ? PxU32((sc.pass.bytes(nt,sc.links,sc.dofs,true)-
                              sc.links*sizeof(a::Response)-sc.dofs*sizeof(a::Vec))/4):0;
            for(PxU32 j=0;j<n;++j)
            {
                const PxU32 k=tree.dof+j;
                const PxU32 component=t==0?3:t==1?1:0;
                const PxU32 off=t<3?start+4*k+component:t==3?12*k+9:controls+20*k+(t==4?6:5);
                const auto* shadow=!active?nullptr:t<3?output+4*(p.bank+4*k+component):input+4*off;
                const float zero=0.f;
                if(!source(table+1+j,t==2 && !e.published?&zero:fields[t]+j,1,shadow,off)) return false;
            }
            continue;
        }
        if(t<15)
        {
            for(PxU32 j=0;j<n;++j)
            {
                const auto& c=*d.getLink(j).bodyCore;
                const PxU32 row=4*nt+40*(tree.first+j);
                const PxU32 out=p.bank+row;
                const PxU32 dest=table+1+j;
                if(t==6 || t==9)
                {
                    if(!frames.valid()) return false;
                    const auto* frame=frames.find(&c);
                    const auto& w=frame?frame->world:c.body2World;
                    const auto& l=frame?frame->local:c.getBody2Actor();
                    if(active && !std::memcmp(&w.p,output+row*4,12) && !std::memcmp(&w.q,output+row*4+16,16) &&
                       !std::memcmp(&l.p,input+row*4,12) && !std::memcmp(&l.q,input+row*4+16,16))
                        words[dest]=out;
                    else
                    {
                        const PxTransform raw[]={w,l};
                        if(!source(dest,raw,14,nullptr,0)) return false;
                    }
                }
                else
                {
                    const PxU32 field=t==7 || t==10?12:t==8 || t==11?8:t==12?20:t==13?16:24;
                    const PxVec3 zero(PxZero);
                    const auto* shadow=active?output+4*(row+field):nullptr;
                    if(t==14)
                    {
                        a::Spatial raw={};
                        if(e.published)
                        {
                            const auto& f=d.getLinkIncomingJointForces()[j];
                            raw={{f.top.x,f.top.y,f.top.z,0},{f.bottom.x,f.bottom.y,f.bottom.z,0}};
                        }
                        if(!source(dest,&raw,8,shadow,out+field)) return false;
                    }
                    else
                    {
                        const auto& v=field==12?c.linearVelocity:field==8?c.angularVelocity:!e.published?zero:
                                      field==20?d.getMotionAcceleration(j).bottom:d.getMotionAcceleration(j).top;
                        if(!source(dest,&v,3,shadow,out+field)) return false;
                    }
                }
            }
            continue;
        }
        const bool fixed=t<=16;
        if(sc.reader.state && e.published)
        {
            resident=sc.reader.state;
            p.attachments=PX_MAX_U32;
            PxU32 row=fixed?e.deviceFixed:e.deviceSpatial;
            for(PxU32 j=0;j<n;++j)
            {
                const PxU32 count=fixed?d.getFixedTendon(j)->getNumJoints():d.getSpatialTendon(j)->getNumAttachments();
                if(t==15 || t==17) words[table+1+j]=4*row;
                else
                {
                    PxU32 sub;
                    if(count>p.nested || !alloc(1+count,sub)) return false;
                    words[table+1+j]=sub;
                    words[sub]=count;
                    for(PxU32 k=0;k<count;++k) words[sub+1+k]=4*(row+1+2*k);
                }
                row+=1+2*count;
            }
            continue;
        }
        const PxU32 first=active && n?reinterpret_cast<const a::TendonRange*>(input+4*ranges)[e.slot].first+
                                      (fixed?d.getSpatialTendonCount():0):0;
        for(PxU32 j=0;j<n;++j)
        {
            auto* f=fixed?d.getFixedTendon(j):nullptr;
            auto* s=fixed?nullptr:d.getSpatialTendon(j);
            const PxU32 pos=springs+8*(first+j);
            const auto* tendon=active?reinterpret_cast<const a::Tendon*>(input+pos*4):nullptr;
            const PxU32 dest=table+1+j;
            if(t==15 || t==17)
            {
                if(f)
                {
                    const a::Vec raw[]={{f->mStiffness,f->mDamping,f->mLimitStiffness,f->mOffset},
                                        {f->mRestLength,f->mLowLimit,f->mHighLimit,0}};
                    if(tendon && !std::memcmp(raw,&tendon->spring,16) &&
                       !std::memcmp(raw+1,input+4*(p.attachments+12*tendon->begin+8),16)) words[dest]=pos+4;
                    else if(!source(dest,raw,8,nullptr,0)) return false;
                }
                else
                {
                    const a::Vec raw={s->mStiffness,s->mDamping,s->mLimitStiffness,s->mOffset};
                    if(!source(dest,&raw,4,tendon?&tendon->spring:nullptr,pos+4)) return false;
                }
                continue;
            }
            const PxU32 count=f?f->getNumJoints():s->getNumAttachments();
            PxU32 sub;
            if(count>p.nested || (tendon && count!=tendon->count) || !alloc(1+count,sub)) return false;
            words[dest]=sub;
            words[sub]=count;
            for(PxU32 k=0;k<count;++k)
            {
                a::Vec raw[2];
                if(f)
                {
                    const auto& v=f->getTendonJoint(k);
                    raw[0]={v.recipCoefficient,float(v.axis),0,v.coefficient};
                }
                else
                {
                    const auto& v=s->getAttachment(k);
                    raw[0]={v.relativeOffset.x,v.relativeOffset.y,v.relativeOffset.z,v.coefficient};
                    raw[1]={v.restLength,v.lowLimit,v.highLimit,0};
                }
                const PxU32 off=tendon?p.attachments+12*(tendon->begin+k)+4:0;
                if(!source(sub+1+k,raw,f?4:8,tendon?input+4*off:nullptr,off)) return false;
            }
        }
    }
    return true;
}

bool SceneArticulationRead::submit(const SceneArticulations& sc,const PxVulkanArticulationRead& r)
{
    constexpr PxU32 strides[]={1,1,1,1,1,1,7,3,3,7,3,3,3,3,6,8,4,4,8};
    const PxU32 t=PxU32(r.type),limit=ctx.properties.limits.maxStorageBufferRange;
    if(t>=PX_ARRAY_SIZE(strides) || !r.indices || !r.data || r.indices==r.data || !r.count ||
       !r.dataBytes || r.indexBytes>limit || r.dataBytes>limit || (r.indexOffset&3) || (r.dataOffset&3) ||
       r.indexOffset>r.indexBytes || r.count>(r.indexBytes-r.indexOffset)/4 || r.dataOffset>r.dataBytes ||
       (r.signal && (r.wait==r.signal || r.statusOffset==VK_WHOLE_SIZE))) return false;
    SceneArticulationReadSlot::Params p={};
    p.type=t;
    p.stride=strides[t];
    p.capacity=objects.size();
    p.indices=PxU32(r.indexOffset/4);
    p.output=PxU32(r.dataOffset/4);
    p.nested=t==16?limits.maxFixedTendonJoints:t==18?limits.maxSpatialTendonAttachments:1;
    const PxU32 outer=t<6?limits.maxDofs:t<9?1:t<15?limits.maxLinks:
                      t<=16?limits.maxFixedTendons:limits.maxSpatialTendons;
    const PxU64 span=PxU64(outer)*p.nested;
    if(span>(r.dataBytes-r.dataOffset)/4/p.stride/r.count) return false;
    p.span=PxU32(span);
    p.items=r.count*PxMax(1u,p.span);
    p.status=PX_MAX_U32;
    if(r.statusOffset!=VK_WHOLE_SIZE)
    {
        if((r.statusOffset&3) || r.statusOffset>r.dataBytes || r.dataBytes-r.statusOffset<4 ||
           (r.statusOffset>=r.dataOffset && r.statusOffset<r.dataOffset+span*r.count*p.stride*4)) return false;
        p.status=PxU32(r.statusOffset/4);
    }
    auto* slot=acquire();
    return slot && slot->record(sc,r,p);
}

bool SceneArticulationReadSlot::record(const SceneArticulations& sc,const PxVulkanArticulationRead& r,Params& p)
{
    if(!pipeline && !init()) return false;
    Buffer indices,data;
    indices.handle=r.indices;
    indices.size=r.indexBytes;
    data.handle=r.data;
    data.size=r.dataBytes;
    const Buffer* resident=&indices;
    if(!snapshot(sc,p,resident) || !begin()) return false;
    const Buffer* bindings[]={resident,&indices,&data,&packet};
    updateBindings(bindings,4);
    bind();
    const PxU32 groups=(p.items+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
    p.width=width*128;
    const VkPipelineStageFlags all=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT;
    const VkPipelineStageFlags compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(cmd,all,compute,0,1,&barrier,0,nullptr,0,nullptr);
    for(;p.stage<2;++p.stage)
    {
        vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(cmd,width,height,1);
        vkCmdPipelineBarrier(cmd,compute,p.stage?all:compute,0,1,&barrier,0,nullptr,0,nullptr);
    }
    return finishRead(r.wait,r.signal);
}
} }

bool physx::PxGetVulkanArticulationGPUAPIMaxCounts(PxScene& scene,PxArticulationGPUAPIMaxCounts& counts)
{
    auto& np=static_cast<NpScene&>(scene);
    NP_READ_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.getSimulationStage()!=Sc::SimulationStage::eCOMPLETE) return false;
    counts=vk::articulationMaxCounts(*sc.getDynamicsContext());
    return true;
}

bool physx::PxGetVulkanArticulationData(PxScene& scene,PxVulkanContext& context,const PxVulkanArticulationRead& request)
{
    auto& np=static_cast<NpScene&>(scene);
    NP_WRITE_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.isAPIWriteForbidden() ||
       np.getSimulationStage()!=Sc::SimulationStage::eCOMPLETE) return false;
    return vk::readArticulations(*sc.getDynamicsContext(),context,request);
}
