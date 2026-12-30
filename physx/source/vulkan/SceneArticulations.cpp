// SPDX-License-Identifier: Apache-2.0
#include "SceneArticulations.h"
#include "TgsBodies.h"
#include "SceneShapes.h"
#include "ScArticulationSim.h"
#include "ScArticulationCore.h"
#include "ScBodySim.h"
#include "PxsSimpleIslandManager.h"
#include "DyArticulationJointCore.h"
#include "DyArticulationTendon.h"
#include "DyArticulationMimicJointCore.h"
#include "lowleveldynamics/shared/DyCpuGpuBiasCoefficient.h"

namespace physx { namespace vk {
namespace a=articulation;
namespace {
a::Vec vec(const PxVec3& v,float w=0) { return {v.x,v.y,v.z,w}; }
a::Vec quat(const PxQuat& q) { return {q.x,q.y,q.z,q.w}; }
PxVec3 xyz(a::Vec v) { return PxVec3(v.x,v.y,v.z); }
}

void SceneArticulations::thresholdSlots(TgsBodySlot* slots) const
{
    for(auto* owner:owners)
    {
        const auto& data=owner->getArticulationData();
        for(PxU32 i=0;i<data.getLinkCount();++i,++slots)
            slots->reportThreshold=data.getLink(i).bodyCore->contactReportThreshold;
    }
}

SceneArticulations::~SceneArticulations()
{
    reader.retireAll();
    writer.retireAll();
    if(reader.state) update.retireAll();
    for(Buffer& buffer:buffers) buffer.destroy(pass.device);
}

bool SceneArticulations::reserve(Slot slot,PxU64 size)
{
    Buffer& b=buffers[slot];
    if(b.size>=size) return true;
    const PxU64 limit=pass.ctx.properties.limits.maxStorageBufferRange;
    if(slot<Upload && size>limit) return false;
    Buffer next;
    if(!next.create(pass.ctx,slot<Upload?PxMin(limit,size+size/2):size,slot>=Upload,false,slot>=Upload))
    {
        next.destroy(pass.device);
        return false;
    }
    b.destroy(pass.device);
    b=next;
    return true;
}

bool SceneArticulations::pack(SceneShapes& shapes,float invScale,const PxU64* offsets)
{
    auto* base=static_cast<PxU8*>(buffers[Upload].mapped);
    auto* trees=reinterpret_cast<a::Tree*>(base+offsets[Trees]);
    auto* bodies=reinterpret_cast<a::Link*>(base+offsets[Links]);
    auto* motion=reinterpret_cast<a::Dof*>(base+offsets[MotionData]);
    auto* frames=reinterpret_cast<a::Frame*>(base+offsets[Joints]);
    auto* controls=reinterpret_cast<a::Control*>(frames+links);
    auto* states=reinterpret_cast<a::TreeSleep*>(base+offsets[State]);
    auto* previous=reinterpret_cast<a::PublishedLink*>(states+owners.size());
    auto* ranges=reinterpret_cast<a::MimicRange*>(controls+dofs);
    auto* rows=mimics?reinterpret_cast<a::Mimic*>(ranges+owners.size()):nullptr;
    auto* slices=mimics?reinterpret_cast<a::TendonRange*>(rows+mimics):reinterpret_cast<a::TendonRange*>(ranges);
    auto* springs=tendons?reinterpret_cast<a::Tendon*>(slices+owners.size()):nullptr;
    auto* points=tendons?reinterpret_cast<a::Attachment*>(springs+tendons):nullptr;
    PxU32 index=0,cursor=0,row=0,spring=0,point=0;
    if(!dofs) motion[0]={};
    for(PxU32 t=0;t<owners.size();++t)
    {
        auto& owner=*owners[t];
        auto& data=owner.getArticulationData();
        const auto& core=owner.getCore().getCore();
        const auto flags=core.flags;
        if(core.gpuRemapIndex>=reader.objects.size()) return false;
        const auto& entry=reader.objects[core.gpuRemapIndex];
        if(entry.owner!=&owner) return false;
        using Dirty=Dy::ArticulationDirtyFlag;
        // Once seeded, all motion and drive commands come from the
        // committed GPU bank. The SDK continues to own topology and limits.
        const bool seeded=reader.state && entry.published;
        const bool resume=!seeded && entry.resumeLinks && core.wakeCounter==0 &&
            !(owner.mGPUDirtyFlags&(Dirty::eDIRTY_ROOT_VELOCITIES|Dirty::eDIRTY_VELOCITIES|
                                    Dirty::eDIRTY_POSITIONS|Dirty::eDIRTY_ROOT_TRANSFORM));
        const auto* last=static_cast<const PxU8*>(buffers[Download].mapped);
        const auto* saved=resume?reinterpret_cast<const a::PublishedLink*>(last+entry.resumeLinks):nullptr;
        const auto* previousJoint=resume?reinterpret_cast<const a::Vec*>(last+entry.resumeJoints):nullptr;
        const a::Tree tree={index,data.getLinkCount(),cursor,data.getDofs()};
        trees[t]=tree;
        if(mimics)
        {
            const PxU32 count=data.getMimicJointCount();
            ranges[t]={row,count,0,0};
            for(PxU32 k=0;k<count;++k)
            {
                const auto& m=*data.getMimicJointCores()[k];
                if(m.linkA>=tree.count || m.linkB>=tree.count) { error=a::BadMimic; return false; }
                rows[row++]={tree.first+m.linkA,m.axisA,tree.first+m.linkB,m.axisB,
                             {m.gearRatio,m.offset,m.naturalFrequency,m.dampingRatio}};
            }
        }
        if(tendons)
        {
            const PxU32 count=data.getSpatialTendonCount(),begin=point;
            slices[t]={spring,count+data.getFixedTendonCount(),begin,0};
            for(PxU32 k=0;k<count;++k)
            {
                auto& tendon=*data.getSpatialTendon(k);
                const PxU32 n=tendon.getNumAttachments();
                const PxU32 from=seeded?1+entry.deviceSpatial+k+2*(point-begin):0;
                springs[spring++]={point,n,a::SpatialTendon,from,
                    seeded?a::Vec{}:a::Vec{tendon.mStiffness,tendon.mDamping,tendon.mLimitStiffness,tendon.mOffset}};
                for(PxU32 j=0;j<n;++j)
                {
                    const auto& v=tendon.getAttachment(j);
                    if(v.linkInd>=tree.count || v.myInd!=j) { error=a::BadTendon; return false; }
                    points[point++]={tree.first+v.linkInd,v.parent,PxU32(v.children),PxU32(v.children>>32),
                                     seeded?a::Vec{}:vec(v.relativeOffset,v.coefficient),
                                     seeded?a::Vec{}:a::Vec{v.restLength,v.lowLimit,v.highLimit,0}};
                }
            }
            const PxU32 fixedBegin=point;
            for(PxU32 k=0;k<data.getFixedTendonCount();++k)
            {
                auto& tendon=*data.getFixedTendon(k);
                const PxU32 n=tendon.getNumJoints();
                const PxU32 from=seeded?1+entry.deviceFixed+k+2*(point-fixedBegin):0;
                springs[spring++]={point,n,a::FixedTendon,from,
                    seeded?a::Vec{}:a::Vec{tendon.mStiffness,tendon.mDamping,tendon.mLimitStiffness,tendon.mOffset}};
                for(PxU32 j=0;j<n;++j)
                {
                    const auto& v=tendon.getTendonJoint(j);
                    if(v.linkInd>=tree.count) { error=a::BadTendon; return false; }
                    points[point++]={tree.first+v.linkInd,v.parent,PxU32(v.children),PxU32(v.children>>32),
                                     seeded?a::Vec{}:a::Vec{v.recipCoefficient,float(v.axis),0,v.coefficient},
                                     seeded || j?a::Vec{}:a::Vec{tendon.mRestLength,tendon.mLowLimit,tendon.mHighLimit,0}};
                }
            }
            slices[t].attachments=point-begin;
        }
        states[t]={core.sleepThreshold,core.wakeCounter,0,0};
        for(PxU32 i=0;i<tree.count;++i,++index)
        {
            const auto& link=data.getLink(i);
            auto& body=*owner.getBodies()[i];
            const auto& rigid=body.getLowLevelBody();
            if(!shapes.collect(rigid,SceneShapes::linkTag|index)) return false;
            const auto& c=*link.bodyCore;
            a::Link& l=bodies[index];
            l={};
            l.tree=t;
            l.parent=tree.first+(i?link.parent:0);
            l.dof=cursor;
            l.fixedBase=!i && (flags&PxArticulationFlag::eFIX_BASE);
            l.flags=a::HasAcceleration;
            if(c.disableGravity) l.flags|=a::DisableGravity;
            if(c.mFlags&PxRigidBodyFlag::eRETAIN_ACCELERATIONS) l.flags|=a::RetainAcceleration;
            l.cfmScale=l.fixedBase?0.f:c.cfmScale*invScale;
            if(!seeded)
            {
                const auto& ext=data.getExternalAcceleration(i);
                l.position=vec(c.body2World.p);
                l.rotation=quat(c.body2World.q);
                l.angular=vec(saved?xyz(saved[i].angularClamp):c.angularVelocity);
                l.linear=vec(saved?xyz(saved[i].linearInvMass):c.linearVelocity);
                l.externalLinear=vec(ext.linear);
                l.externalAngular=vec(ext.angular);
            }
            // The fourth lane carries the island node, never a world coordinate.
            const PxU32 node=body.getNodeIndex().index();
            PxMemCopy(&l.position.w,&node,sizeof(node));
            l.inverseInertiaMass=vec(c.inverseInertia,c.inverseMass);
            l.dampingLimits={c.linearDamping,c.angularDamping,c.maxLinearVelocitySq,c.maxAngularVelocitySq};
            auto& prev=previous[index];
            prev={};
            // The solver only consumes sleep and mass fields of the first
            // bank. SceneShapes uses these two rows for the local COM.
            prev.position=vec(c.getBody2Actor().p);
            prev.rotation=quat(c.getBody2Actor().q);
            prev.angularClamp.w=c.maxPenBias;
            prev.linearInvMass.w=c.inverseMass;
            prev.sleepLinearWake=vec(rigid.mSleepLinVelAcc,c.wakeCounter);
            prev.sleepAngular=vec(rigid.mSleepAngVelAcc);
            if(reader.state)
            {
                // These input rows are unused by the solver. Pair the
                // last committed location with the new active ordering.
                const PxU32 oldBase=entry.deviceBase;
                const PxU32 nextBase=12*tree.first+2*tree.dof;
                const PxU32 jointOffset=12*tree.count+2*(cursor-tree.dof);
                const PxU32 route[]={entry.published?oldBase+12*i:PX_MAX_U32,oldBase+jointOffset,
                                     nextBase+12*i,nextBase+jointOffset};
                PxMemCopy(&prev.acceleration.top,route,16);
            }
            frames[index]={};
            if(!i) continue;
            const auto& joint=data.getJointData(i);
            if(!link.inboundJoint || link.parent>=i || joint.nbDof>3 || joint.jointOffset!=cursor-tree.dof ||
               joint.nbDof>tree.dofs-(cursor-tree.dof)) return false;
            const auto& j=*link.inboundJoint;
            frames[index]={vec(j.parentPose.p),quat(j.parentPose.q),vec(j.childPose.p),quat(j.childPose.q),{}};
            l.jointType=j.jointType;
            l.dofs=joint.nbDof;
            for(PxU32 k=0;k<l.dofs;++k,++cursor)
            {
                const PxU32 axis=j.dofIds[k],id=cursor-tree.dof;
                if(axis>=PxArticulationAxis::eCOUNT) return false;
                const auto& drive=j.drives[axis];
                const auto& env=drive.envelope;
                const auto& fr=j.frictionParams[axis];
                const auto& lim=j.limits[axis];
                float force=0,velocity=0;
                a::Vec command={0,0,0,j.frictionCoefficient};
                if(!seeded)
                {
                    force=data.getJointForces()[id];
                    velocity=previousJoint?previousJoint[id].y:data.getJointVelocities()[id];
                    command.x=data.getJointPositions()[id];
                    command.y=data.getJointTargetPositions()[id];
                    command.z=data.getJointTargetVelocities()[id];
                    if(reader.state)
                    {
                        const a::Vec driveState={force,command.y,command.z,0};
                        PxMemCopy(reinterpret_cast<PxU8*>(&prev)+80+16*k,&driveState,16);
                    }
                }
                motion[cursor]={{0,0,0,velocity},{0,0,0,j.maxJointVelocity[axis]},
                                {j.armature[axis],force,force,0}};
                controls[cursor]={axis,PxU32(j.motion[axis]),PxU32(drive.driveType),
                    (flags&PxArticulationFlag::eDRIVE_LIMITS_ARE_FORCES)?1u:0u,
                    command,
                    {drive.stiffness,drive.damping,drive.maxForce,env.maxEffort},
                    {lim.low,lim.high,env.speedEffortGradient,env.velocityDependentResistance},
                    {fr.staticFrictionEffort,fr.dynamicFrictionEffort,fr.viscousFrictionCoefficient,env.maxActuatorVelocity}};
            }
        }
        if(cursor-tree.dof!=tree.dofs) return false;
    }
    return true;
}

bool SceneArticulations::prepare(SceneShapes& shapes,const IG::IslandSim& sim,const PxVec3& gravity,float timestep,float scale,
                               bool tgs,bool substeps,bool split,bool noSleep,PxU32& pos,PxU32& vel)
{
    error=links=dofs=mimics=tendons=attachments=0;
    dt=timestep;
    disableSleep=noSleep;
    if(!reader.nextFrame() || !writer.wait() || (reader.state && !update.waitForState())) return false;
    owners.clear();
    const PxU32 count=sim.getNbActiveNodes(IG::Node::eARTICULATION_TYPE);
    if(!count)
    {
        for(auto& entry:reader.objects) entry.resumeLinks=0;
        return true;
    }
    const auto* nodes=sim.getActiveNodes(IG::Node::eARTICULATION_TYPE);
    if(!owners.reserve(count)) return false;
    for(PxU32 i=0;i<count;++i)
    {
        auto* owner=Sc::getArticulationSim(sim,nodes[i]);
        if(!owner) return false;
        const auto& data=owner->getArticulationData();
        if(!data.getLinkCount() || data.getLinkCount()!=owner->getNbBodies() ||
           data.getLinkCount()>PX_MAX_U32-links || data.getDofs()>PX_MAX_U32-dofs) return false;
        if(data.getMimicJointCount()>PX_MAX_U32-mimics) return false;
        mimics+=data.getMimicJointCount();
        if(data.getSpatialTendonCount()>PX_MAX_U32-tendons) return false;
        tendons+=data.getSpatialTendonCount();
        for(PxU32 j=0;j<data.getSpatialTendonCount();++j)
        {
            auto* tendon=data.getSpatialTendon(j);
            const PxU32 n=tendon?tendon->getNumAttachments():0;
            if(!n || n>64 || n>PX_MAX_U32-attachments) { error=a::BadTendon; return false; }
            attachments+=n;
        }
        if(data.getFixedTendonCount()>PX_MAX_U32-tendons) return false;
        tendons+=data.getFixedTendonCount();
        for(PxU32 j=0;j<data.getFixedTendonCount();++j)
        {
            auto* tendon=data.getFixedTendon(j);
            const PxU32 n=tendon?tendon->getNumJoints():0;
            if(!n || n>64 || n>PX_MAX_U32-attachments) { error=a::BadTendon; return false; }
            attachments+=n;
        }
        links+=data.getLinkCount();
        dofs+=data.getDofs();
        pos=PxMax(pos,PxU32(owner->getIterationCounts())&255u);
        vel=PxMax(vel,PxU32(owner->getIterationCounts())>>8);
        owners.pushBack(owner);
    }
    if(!pos || (reader.state && !noSleep) || (!ready && !pass.init())) return false;
    ready=true;
    const PxU64 bank=pass.stateBytes(count,links)/2,jointBytes=PxU64(dofs)*sizeof(a::Vec);
    const PxU64 sizes[]={PxU64(count)*sizeof(a::Tree),PxU64(links)*sizeof(a::Link),
                         PxU64(PxMax(1u,dofs))*sizeof(a::Dof),
                         pass.inputBytes(count,links,dofs,mimics,tendons,attachments),bank};
    PxU64 offsets[State+1],total=0;
    for(PxU32 i=0;i<=State;++i)
    {
        offsets[i]=total;
        uploads[i]={total,0,sizes[i]};
        total+=sizes[i];
        if(!reserve(Slot(i),i==State?2*bank:sizes[i])) return false;
    }
    // pack() may still read velocities from the preceding GPU result.
    if(!reserve(Upload,total) || !pack(shapes,1.f/scale,offsets)) return false;
    for(auto& entry:reader.objects) entry.resumeLinks=0;
    if(reader.state && !reserve(Pending,PxU64(links)*192+PxU64(dofs)*32+PxU64(tendons)*16+PxU64(attachments)*32)) return false;
    if(!reserve(Download,reader.state?16:16+bank+jointBytes)) return false;
    shapes.endLinks(buffers[State],count,links);
    step=tgs?dt/float(pos):dt;
    gravityDt=vec(gravity,dt);
    Dy::BiasCoefficientCollection bias;
    bias.set(true,tgs,pos);
    schedule={&pass,bias.articulation,tgs,tgs && substeps,split};
    return true;
}

bool SceneArticulations::mapContacts(const IG::IslandSim& sim,PxArray<RigidPartition::LinkRange>& ranges,
                                     a::LinkContact* properties) const
{
    if(!ranges.resize(sim.getNbNodes())) return false;
    PxMemZero(ranges.begin(),size_t(ranges.size())*sizeof(RigidPartition::LinkRange));
    const auto* nodes=sim.getActiveNodes(IG::Node::eARTICULATION_TYPE);
    PxU32 at=0;
    for(PxU32 t=0;t<owners.size();++t)
    {
        const auto& data=owners[t]->getArticulationData();
        if(nodes[t].index()>=ranges.size()) return false;
        ranges[nodes[t].index()]={at,data.getLinkCount()};
        for(PxU32 i=0;i<data.getLinkCount();++i)
        {
            const auto& core=*data.getLink(i).bodyCore;
            properties[at++]={core.maxPenBias,core.offsetSlop,{}};
        }
    }
    return at==links;
}

bool SceneArticulations::configure(ArticulationInertia::ContactSetup* contacts)
{
    const PxU32 count=owners.size();
    if(!count) return !contacts;
    ArticulationInertia::JointSetup setup={buffers[Joints],step,schedule.tgs,true,true,&buffers[State],mimics,tendons,attachments};
    PxU64 bytes=pass.bytes(count,links,dofs,true,0,0,true,true,true,mimics,attachments);
    hasContacts=contacts!=nullptr;
    deferred=contacts && contacts->pool && contacts->pool->mixed;
    betweenTrees=contacts && contacts->pool && !deferred;
    if(contacts)
    {
        auto& c=*contacts;
        setup.contacts=&c;
        bytes+=pass.contactBytes(c.patches,c.points,c.staticCount?links:0,c.selfCount?count:0,c.joints?c.joints->rows:0)+
               c.history->claimBytes()+(c.reports?c.reports->claimBytes():0);
        if(c.groups)
        {
            const PxU64 slots=PxU64(count)*c.groups;
            if(slots>PX_MAX_U32 || !reserve(External,PxU64(count)*sizeof(a::ImpulseRange)+slots*sizeof(a::ImpulseSlab)) ||
               !reserve(Work,pass.contactWorkBytes(c.bodies,c.patches,PxU32(slots),count,true))) return false;
            setup.externalImpulses=&buffers[External];
            setup.slabs=PxU32(slots);
            c.work=&buffers[Work];
        }
    }
    if(!reserve(Scratch,bytes)) return false;
    if(reader.state)
    {
        if(!exchange.pipeline)
        {
            static const PxU32 code[]={
#include "SceneArticulationState.inl"
            };
            if(!exchange.create(code,sizeof(code),sizeof(StateParams),4,exchangeSets,3)) return false;
        }
        const Buffer* slots[]={buffers[Live].handle?&buffers[Live]:&buffers[Trees],&buffers[State],
                              &buffers[Links],&buffers[MotionData]};
        exchange.updateBindings(slots,4);
        slots[3]=&buffers[Joints];
        exchange.updateBindings(slots,4,exchangeSets[0]);
        if(tendons)
        {
            slots[2]=&buffers[Pending];
            exchange.updateBindings(slots,4,exchangeSets[2]);
            slots[2]=&buffers[Links];
        }
        slots[0]=&buffers[Pending];
        slots[3]=&buffers[Scratch];
        exchange.updateBindings(slots,4,exchangeSets[1]);
    }
    return pass.prepare(count,links,dofs,gravityDt,schedule.substeps,true,buffers[Trees],buffers[Links],
                        buffers[MotionData],buffers[Scratch],nullptr,0,0,&setup);
}

void SceneArticulations::recordState(VkCommandBuffer cmd,PxU32 stage)
{
    const PxU32 count=owners.size();
    const PxU64 end=pass.bytes(count,links,dofs,true)-PxU64(links)*sizeof(a::Response);
    const PxU32 blocks=((stage==3?tendons:links)+127)/128,height=(blocks+65534)/65535;
    const PxU32 springs=6*links+5*dofs+(mimics?count+2*mimics:0)+count;
    const StateParams params={count,links,PxU32(end/16-dofs),stage,springs,tendons,12*links+2*dofs,
                              128*((blocks+height-1)/height)};
    const auto stages=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkMemoryBarrier order={};
    order.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    order.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    order.dstAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd,stages,stages,0,1,&order,0,nullptr,0,nullptr);
    exchange.bind(cmd,stage?exchangeSets[stage-1]:VK_NULL_HANDLE);
    vkCmdPushConstants(cmd,exchange.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(cmd,params.width/128,height,1);
    vkCmdPipelineBarrier(cmd,stages,stages,0,1,&order,0,nullptr,0,nullptr);
}

bool SceneArticulations::recordBegin(VkCommandBuffer cmd)
{
    if(owners.empty()) return true;
    for(PxU32 i=0;i<=State;++i)
        vkCmdCopyBuffer(cmd,buffers[Upload].handle,buffers[i].handle,1,&uploads[i]);
    if(reader.state)
    {
        recordState(cmd,0);
        if(dofs) recordState(cmd,1);
        if(tendons) recordState(cmd,3);
    }
    // Mixed preparation needs the rigid frames produced by TgsFrame::gather.
    return deferred || pass.recordScene(cmd);
}

bool SceneArticulations::recordStandalone(VkCommandBuffer cmd,PxU32 pos,PxU32 vel,bool frictionEveryIteration,IslandIterations* particles)
{
    if(owners.empty()) return true;
    float elapsed=0;
    for(PxU32 i=0;i<pos+vel;++i)
    {
        const bool velocity=i>=pos;
        const bool friction=velocity || schedule.tgs || frictionEveryIteration || pos-i<=3;
        if(!schedule.beforeContacts(cmd,elapsed,velocity)) return false;
        if(betweenTrees)
        {
            if(!pass.recordOutputVelocity(cmd)) return false;
            // Match the mixed rigid path when the pool holds only links.
            if(particles) particles->beforeInternal();
            if(!pass.recordCoupledContacts(cmd,elapsed,velocity,friction)) return false;
        }
        if(!schedule.solveInternal(cmd,elapsed,velocity,friction)) return false;
        if(particles && !particles->iterate(i)) return false;
        if(!schedule.advance(cmd,velocity,i+1==pos)) return false;
        if(schedule.tgs && !velocity) elapsed+=step;
    }
    if(particles && !particles->finishIterations()) return false;
    return !hasContacts || pass.recordContactReports(cmd);
}

bool SceneArticulations::recordEnd(VkCommandBuffer cmd)
{
    if(owners.empty()) return true;
    const PxU32 count=owners.size();
    const PxU64 bank=uploads[State].size,jointBytes=PxU64(dofs)*sizeof(a::Vec);
    if(!pass.recordFinalize(cmd) || !pass.recordPublish(cmd,false,disableSleep)) return false;
    if(reader.state) recordState(cmd,2);
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
    const PxU64 jointOffset=pass.bytes(count,links,dofs,true)-PxU64(links)*sizeof(a::Response)-jointBytes;
    const VkBufferCopy parts[]={{0,0,16},{jointOffset,16+bank,jointBytes}};
    const VkBufferCopy state={bank,16,bank};
    vkCmdCopyBuffer(cmd,buffers[Scratch].handle,buffers[Download].handle,!reader.state && dofs?2:1,parts);
    if(!reader.state) vkCmdCopyBuffer(cmd,buffers[State].handle,buffers[Download].handle,1,&state);
    return true;
}

bool SceneArticulations::validate()
{
    if(owners.empty()) return true;
    error=*static_cast<const PxU32*>(buffers[Download].mapped);
    return error==0;
}

void SceneArticulations::publish()
{
    if(owners.empty()) return;
    if(reader.state)
    {
        // Commit only after all island and FEM status checks succeeded.
        PxSwap(buffers[Live],buffers[Pending]);
        PxU32 slot=0,base=0,spring=12*links+2*dofs;
        for(auto* owner:owners)
        {
            reader.publish(*owner,slot++);
            const auto& d=owner->getArticulationData();
            auto& entry=reader.objects[owner->getCore().getCore().gpuRemapIndex];
            entry.deviceBase=base;
            entry.deviceSpatial=spring;
            for(PxU32 j=0;j<d.getSpatialTendonCount();++j)
                spring+=1+2*d.getSpatialTendon(j)->getNumAttachments();
            entry.deviceFixed=spring;
            for(PxU32 j=0;j<d.getFixedTendonCount();++j)
                spring+=1+2*d.getFixedTendon(j)->getNumJoints();
            base+=12*d.getLinkCount()+2*d.getDofs();
            owner->clearGPUDirtyFlags();
        }
        return;
    }
    const auto* states=reinterpret_cast<const a::TreeSleep*>(static_cast<const PxU8*>(buffers[Download].mapped)+16);
    const auto* bodies=reinterpret_cast<const a::PublishedLink*>(states+owners.size());
    const auto* joint=reinterpret_cast<const a::Vec*>(bodies+links);
    PxU32 slot=0;
    for(auto* owner:owners)
    {
        reader.publish(*owner,slot++);
        auto& data=owner->getArticulationData();
        data.setDt(dt);
        data.setDataDirty(true);
        owner->getCore().setWakeCounterInternal(states->wake);
        owner->clearGPUDirtyFlags();
        const bool deactivate=(states->flags&PxsRigidBody::eDEACTIVATE_THIS_FRAME)!=0;
        if(deactivate)
        {
            // Sc already advances island sleep readiness on the following frame.
            // PxgPostSolveArticulationTask zeros only the SDK copy. An
            // active neighbour may prevent the island going to sleep.
            auto& entry=reader.objects[owner->getCore().getCore().gpuRemapIndex];
            const auto* base=static_cast<const PxU8*>(buffers[Download].mapped);
            entry.resumeLinks=PxU64(reinterpret_cast<const PxU8*>(bodies)-base);
            entry.resumeJoints=PxU64(reinterpret_cast<const PxU8*>(joint)-base);
        }
        ++states;
        for(PxU32 i=0;i<data.getLinkCount();++i,++bodies)
        {
            auto& rigid=owner->getBodies()[i]->getLowLevelBody();
            rigid.saveLastCCDTransform();
            auto& c=rigid.getCore();
            const auto q=bodies->rotation;
            c.body2World=PxTransform(xyz(bodies->position),PxQuat(q.x,q.y,q.z,q.w));
            c.angularVelocity=deactivate?PxVec3(PxZero):xyz(bodies->angularClamp);
            c.linearVelocity=deactivate?PxVec3(PxZero):xyz(bodies->linearInvMass);
            c.wakeCounter=c.solverWakeCounter=bodies->sleepLinearWake.w;
            rigid.mSleepLinVelAcc=xyz(bodies->sleepLinearWake);
            rigid.mSleepAngVelAcc=xyz(bodies->sleepAngular);
            data.getMotionVelocity(i)=Cm::SpatialVectorF(c.angularVelocity,c.linearVelocity);
            data.getMotionAcceleration(i)=Cm::SpatialVectorF(xyz(bodies->acceleration.top),xyz(bodies->acceleration.bottom));
            data.getLinkIncomingJointForces()[i]=Cm::SpatialVectorF(xyz(bodies->incoming.top),xyz(bodies->incoming.bottom));
        }
        for(PxU32 j=0;j<data.getDofs();++j,++joint)
        {
            data.getJointAccelerations()[j]=joint->x;
            data.getJointVelocities()[j]=data.getJointNewVelocities()[j]=deactivate?0.f:joint->y;
            data.getJointPositions()[j]=joint->w;
        }
    }
}
} }
