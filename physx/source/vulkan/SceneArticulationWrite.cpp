// SPDX-License-Identifier: Apache-2.0
#include "NpScene.h"
#include "NpCheck.h"
#include "SceneArticulationRead.h"
#include "SceneArticulationWrite.h"
#include "SceneDynamics.h"
#include "ScArticulationSim.h"
#include "ScArticulationCore.h"
#include "ScBodySim.h"
#include "DyArticulationTendon.h"
#include "PxArticulationTendonData.h"

namespace physx { namespace vk {

bool SceneArticulationWrite::init()
{
    static_assert(sizeof(Params)==44 && PxArticulationGPUAPIWriteType::eSPATIAL_TENDON_ATTACHMENT==13,
                  "Articulation write layout");
    static const PxU32 code[]={
#include "SceneArticulationWrite.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4);
}

// Storage for the transaction is compact in the scene's actual topology.
// No count * scene maxima allocation, no mapping of the user's selection.
// [status, ID -> header ...] [claim, outer count, payload, optional metadata ...]
bool SceneArticulationWrite::prepare(const SceneArticulationRead& registry,const Params& p,bool asynchronous)
{
    const PxU32 limit=ctx.properties.limits.maxStorageBufferRange/4;
    if(p.capacity>=limit || !reserve(1+p.capacity,0)) return false;
    PxU32 used=1+p.capacity;
    auto* words=static_cast<PxU32*>(packet.mapped);
    PxMemZero(words,size_t(used)*4);
    const PxU32 t=p.type;
    if((t==8 || t==9) && !registry.mass.valid()) return false;
    if((t==5 || t==9) && !registry.frames.valid()) return false;
    for(PxU32 id=0;id<p.capacity;++id)
    {
        auto* owner=registry.objects[id].owner;
        // An asynchronous transaction cannot publish into the SDK seed
        // of a newly inserted tree. A selected hole rejects all writes.
        if(!owner || (asynchronous && !registry.objects[id].published)) continue;
        auto& d=owner->getArticulationData();
        const PxU32 n=t<5?d.getDofs():t<8?1:t<10?d.getLinkCount():
                      t<12?d.getFixedTendonCount():d.getSpatialTendonCount();
        const bool nested=t==11 || t==13;
        const auto& entry=registry.objects[id];
        const bool deviceOnly=registry.state && entry.published;
        const PxU64 meta=deviceOnly && t<2?1:t==5?7:t==8?n:t==9?7ull*n:nested?2ull*n:deviceOnly && t>=10?n:0;
        const PxU32 h=used;
        const PxU64 head=3+meta;
        if(head>limit-used || !reserve(used+PxU32(head),used)) return false;
        used+=PxU32(head);
        words=static_cast<PxU32*>(packet.mapped);
        words[1+id]=h;
        words[h]=0;
        words[h+1]=n;
        words[h+2]=used;
        PxU32* aux=words+h+3;
        PxU64 payload=PxU64(n)*p.stride;
        if(deviceOnly)
        {
            // Bit 31 distinguishes device rows from packet word offsets.
            words[h+2]=0x80000000u | (entry.deviceBase+(t<5?12*d.getLinkCount():0));
            if(t<2) aux[0]=entry.deviceBase;
            payload=0;
        }
        if(deviceOnly && t>=10)
        {
            PxU32 row=t<12?entry.deviceFixed:entry.deviceSpatial;
            for(PxU32 j=0;j<n;++j)
            {
                const PxU32 children=t<12?d.getFixedTendon(j)->getNumJoints():d.getSpatialTendon(j)->getNumAttachments();
                if(nested)
                {
                    if(children>p.nested) return false;
                    aux[2*j]=children;
                    aux[2*j+1]=row+1;
                }
                else aux[j]=row;
                row+=1+2*children;
            }
        }
        else if(nested)
        {
            payload=0;
            for(PxU32 j=0;j<n;++j)
            {
                const PxU32 children=t==11?d.getFixedTendon(j)->getNumJoints():d.getSpatialTendon(j)->getNumAttachments();
                if(children>p.nested || payload>limit-used) return false;
                aux[2*j]=children;
                aux[2*j+1]=used+PxU32(payload);
                payload+=PxU64(children)*p.stride;
            }
        }
        else if(t==8 || t==9)
        {
            for(PxU32 j=0;j<n;++j)
            {
                const auto& c=*d.getLink(j).bodyCore;
                const auto* prior=registry.mass.find(&c);
                if(t==8) PxMemCopy(aux+j,prior?&prior->inverse:&c.inverseMass,4);
                else
                {
                    if(payload)
                    {
                        const auto* frame=registry.frames.find(&c);
                        PxMemCopy(aux+7*j,frame?&frame->world.q:&c.body2World.q,16);
                    }
                    PxMemCopy(aux+7*j+4,prior?&prior->inertia:&c.inverseInertia,12);
                }
            }
        }
        else if(t==5)
        {
            const auto& c=*d.getLink(0).bodyCore;
            const auto* frame=registry.frames.find(&c);
            PxMemCopy(aux,frame?&frame->local:&c.getBody2Actor(),28);
        }
        if(payload>limit-used || !reserve(used+PxU32(payload),used)) return false;
        used+=PxU32(payload);
        words=static_cast<PxU32*>(packet.mapped);
    }
    return true;
}

static PxU32 motionMask(PxU32 type)
{
    using Write=PxArticulationGPUAPIWriteType;
    if(type==Write::eJOINT_POSITION || type==Write::eROOT_GLOBAL_POSE) return 1;
    if(type==Write::eJOINT_VELOCITY || type==Write::eROOT_LINEAR_VELOCITY || type==Write::eROOT_ANGULAR_VELOCITY) return 2;
    return 0;
}

// SceneReadQueue calls wait before slot reuse and before a frame can
// replace the live bank. Only the status and owner claims cross to the
// host. Pose and velocity writes have already committed on the GPU.
bool SceneArticulationWrite::wait()
{
    if(!SceneReadPass::wait()) return false;
    if(!deferred) return true;
    if(!dirty)
    {
        if(!retirePropagation()) return false;
        --deferred->pendingMotion;
        deferred=nullptr;
        return true;
    }
    const auto* words=static_cast<const PxU32*>(packet.mapped);
    if(!words[0])
    {
        for(PxU32 id=0;id<capacity;++id)
        {
            const PxU32 h=words[1+id];
            if(!h || !words[h] || !words[h+1]) continue;
            auto& entry=deferred->objects[id];
            // Recycled owners are unpublished until the next simulation,
            // which always drains this queue before replacing the bank.
            if(!entry.published) continue;
            entry.kinematic|=dirty;
            deferred->needsUpdate=true;
        }
    }
    --deferred->pendingMotion;
    deferred=nullptr;
    return true;
}

// The GPU has validated, transformed and scattered the entire batch.
// Publish the resulting SDK mirrors for subsequent scene packing and reads.
void SceneArticulationWrite::publish(SceneArticulationRead& registry,const Params& p,PxReal wake)
{
    const auto* words=static_cast<const PxU32*>(packet.mapped);
    const PxU32 t=p.type;
    for(PxU32 id=0;id<p.capacity;++id)
    {
        const PxU32 h=words[1+id];
        if(!h || !words[h] || !words[h+1]) continue;
        auto& owner=*registry.objects[id].owner;
        auto& d=owner.getArticulationData();
        const PxU32 n=words[h+1];
        const bool deviceOnly=(words[h+2]&0x80000000u)!=0;
        const auto* raw=deviceOnly?nullptr:words+words[h+2];
        if(!deviceOnly && t<5)
        {
            float* fields[]={d.getJointPositions(),d.getJointVelocities(),d.getJointForces(),
                             d.getJointTargetVelocities(),d.getJointTargetPositions()};
            PxMemCopy(fields[t],raw,4*n);
            if(t==1) PxMemCopy(d.getJointNewVelocities(),raw,4*n);
        }
        else if(!deviceOnly && t<8)
        {
            auto& root=*d.getLink(0).bodyCore;
            if(t==5)
            {
                PxTransform world;
                PxMemCopy(&world,raw,sizeof(world));
                root.body2World=registry.publishWorld(root,world);
            }
            else
            {
                PxMemCopy(t==6?&root.linearVelocity:&root.angularVelocity,raw,12);
                d.getMotionVelocity(0)=Cm::SpatialVectorF(root.angularVelocity,root.linearVelocity);
            }
        }
        else if(!deviceOnly && (t==8 || t==9))
        {
            for(PxU32 j=0;j<n;++j)
            {
                PxVec3 acceleration;
                PxMemCopy(&acceleration,raw+j*3,12);
                owner.getBodies()[j]->setSpatialAcceleration(t==8?&acceleration:nullptr,t==9?&acceleration:nullptr);
            }
        }
        else if(!deviceOnly && t>=10)
        {
            for(PxU32 j=0;j<n;++j)
            {
                auto* f=t<12?d.getFixedTendon(j):nullptr;
                auto* s=t<12?nullptr:d.getSpatialTendon(j);
                if(t==10 || t==12)
                {
                    Dy::ArticulationTendon& tendon=f?static_cast<Dy::ArticulationTendon&>(*f):*s;
                    PxGpuFixedTendonData params;
                    PxMemCopy(&params,raw+j*p.stride,4*p.stride);
                    tendon.mStiffness=params.stiffness;
                    tendon.mDamping=params.damping;
                    tendon.mLimitStiffness=params.limitStiffness;
                    tendon.mOffset=params.offset;
                    if(f)
                    {
                        f->mLowLimit=params.lowLimit;
                        f->mHighLimit=params.highLimit;
                        f->mRestLength=params.restLength;
                    }
                }
                else
                {
                    const PxU32 count=words[h+3+2*j];
                    const auto* src=words+words[h+4+2*j];
                    for(PxU32 k=0;k<count;++k,src+=p.stride)
                    {
                        if(f)
                        {
                            PxGpuTendonJointCoefficientData val;
                            PxMemCopy(&val,src,sizeof(val));
                            auto& joint=f->getTendonJoint(k);
                            joint.axis=PxU16(val.axis);
                            joint.coefficient=val.coefficient;
                            joint.recipCoefficient=val.recipCoefficient;
                        }
                        else
                        {
                            PxGpuTendonAttachmentData val;
                            PxMemCopy(&val,src,sizeof(val));
                            auto& point=s->getAttachment(k);
                            point.relativeOffset=val.relativeOffset;
                            point.restLength=val.restLength;
                            point.coefficient=val.coefficient;
                            point.lowLimit=val.lowLimit;
                            point.highLimit=val.highLimit;
                        }
                    }
                }
            }
        }
        const PxU32 mask=motionMask(t);
        if(mask) registry.objects[id].resumeLinks=0;
        registry.objects[id].kinematic|=mask;
        if(registry.objects[id].kinematic) registry.needsUpdate=true;
        if(deviceOnly) continue;
        d.setDataDirty(true);
        owner.internalWakeUp(wake);
    }
}

bool SceneArticulationWrite::submit(SceneArticulationRead& registry,const PxVulkanArticulationWrite& r,
                                   PxReal wake,bool asynchronous)
{
    constexpr PxU32 strides[]={1,1,1,1,1,7,3,3,3,3,8,4,4,8};
    const PxU32 t=PxU32(r.type),limit=ctx.properties.limits.maxStorageBufferRange;
    if(asynchronous && (!registry.state || !r.signal || r.completionStatus)) return false;
    if(t>=PX_ARRAY_SIZE(strides) || !r.indices || !r.data || r.indices==r.data || !r.count ||
       !r.dataBytes || r.indexBytes>limit || r.dataBytes>limit || (r.indexOffset&3) || (r.dataOffset&3) ||
       r.indexOffset>r.indexBytes || r.count>(r.indexBytes-r.indexOffset)/4 || r.dataOffset>r.dataBytes ||
       (r.signal && (r.wait==r.signal || r.statusOffset==VK_WHOLE_SIZE))) return false;
    const auto& limits=registry.counts();
    Params p={};
    p.type=t;
    p.stride=strides[t];
    p.capacity=registry.objects.size();
    p.indices=PxU32(r.indexOffset/4);
    p.input=PxU32(r.dataOffset/4);
    p.nested=t==11?limits.maxFixedTendonJoints:t==13?limits.maxSpatialTendonAttachments:1;
    const PxU32 outer=t<5?limits.maxDofs:t<8?1:t<10?limits.maxLinks:
                      t<12?limits.maxFixedTendons:limits.maxSpatialTendons;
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
    if((!pipeline && !init()) || !prepare(registry,p,asynchronous) || !begin()) return false;
    Buffer indices,data;
    indices.handle=r.indices;
    indices.size=r.indexBytes;
    data.handle=r.data;
    data.size=r.dataBytes;
    const Buffer* bindings[]={&indices,&data,&packet,registry.state && registry.state->handle?registry.state:&packet};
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
    if(asynchronous)
    {
        if(!submitRead(r.wait,r.signal)) return false;
        dirty=motionMask(t);
        if(dirty)
        {
            capacity=p.capacity;
            deferred=&registry;
            ++registry.pendingMotion;
        }
        return true;
    }
    if(!submitAndWait(r.wait,r.signal)) return false;
    const PxU32 status=*static_cast<const PxU32*>(packet.mapped);
    if(r.completionStatus) *r.completionStatus=status;
    if(status) return false;
    publish(registry,p,wake);
    return true;
}
} }

bool physx::PxSetVulkanArticulationData(PxScene& scene,PxVulkanContext& context,const PxVulkanArticulationWrite& request)
{
    if(request.completionStatus) *request.completionStatus=PX_MAX_U32;
    auto& np=static_cast<NpScene&>(scene);
    NP_WRITE_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.isAPIWriteForbidden() ||
       !np.vulkanAccessReady()) return false;
    return vk::writeArticulations(*sc.getDynamicsContext(),context,request,np.getWakeCounterResetValueInternal());
}

bool physx::PxSubmitVulkanArticulationWrite(PxScene& scene,PxVulkanContext& context,
                                            const PxVulkanArticulationWrite& request)
{
    auto& np=static_cast<NpScene&>(scene);
    NP_WRITE_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.isAPIWriteForbidden() || !np.vulkanAccessReady()) return false;
    return vk::writeArticulations(*sc.getDynamicsContext(),context,request,0,true);
}
