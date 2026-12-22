// SPDX-License-Identifier: Apache-2.0
#include "SceneDynamics.h"
#include "BroadPhase.h"
#include "PrimitiveNphase.h"
#include "ConvexHull.h"
#include "RigidPartition.h"
#include "TgsBodies.h"
#include "PxsContext.h"
#include "PxsNphaseImplementationContext.h"
#include "PxsSimpleIslandManager.h"
#include "PxsContactManager.h"
#include "PxsMaterialManager.h"
#include "PxvGeometry.h"
#include "DyContext.h"
#include "lowleveldynamics/shared/DyCpuGpuBiasCoefficient.h"

namespace physx { namespace vk {
namespace {
TgsVector pack(const PxVec3& v,float w=0) { return {v.x,v.y,v.z,w}; }
TgsVector pack(const PxQuat& q) { return {q.x,q.y,q.z,q.w}; }
PxVec3 unpack(TgsVector v) { return PxVec3(v.x,v.y,v.z); }

// Both references follow the output across swap removal and refresh. Zero
// means newly registered, including when the pool reuses the same address.
struct History
{
    PxU32 contact,friction;
    static History read(const PxsContactManagerOutput& out)
    {
        History h;
        PxMemCopy(&h,out.pad,sizeof(h));
        return h;
    }
    void write(PxsContactManagerOutput& out) const
    {
        static_assert(sizeof(out.pad)==sizeof(History),"manager history");
        PxMemCopy(out.pad,this,sizeof(*this));
    }
};

bool packShape(PrimitiveShape& s,const PxsShapeCore& core)
{
    const PxGeometry& g=core.mGeometry.getGeometry();
    s={0,0,0,PxU32(g.getType()),core.mMaterialIndex,{}};
    switch(g.getType())
    {
    case PxGeometryType::ePLANE: break;
    case PxGeometryType::eCONVEXMESH: break; // instance scale and offsets assigned by ConvexHulls
    case PxGeometryType::eSPHERE: s.x=static_cast<const PxSphereGeometry&>(g).radius; break;
    case PxGeometryType::eCAPSULE:
    {
        const PxCapsuleGeometry& c=static_cast<const PxCapsuleGeometry&>(g);
        s.x=c.halfHeight;
        s.y=c.radius;
        break;
    }
    case PxGeometryType::eBOX:
    {
        const PxVec3 ext=static_cast<const PxBoxGeometry&>(g).halfExtents;
        s.x=ext.x; s.y=ext.y; s.z=ext.z;
        break;
    }
    default: return false;
    }
    return true;
}

void makeVisible(VkCommandBuffer cmd);

class SceneDynamics final : public Dy::Context,public PxsBatchNphase
{
    PxsContext& ll;
    Bp::BroadPhase& bp;
    PrimitiveNphase np;
    ConvexHulls hulls;
    TgsBodies solver;
    RigidPartition partition;
    TgsPartitionPlan plan;
    ContactEvents events;
    PartitionBucket bucket={};
    PxU32 pointLimit=2,previousPcmPairs=0;
    const PxU32 maxPartitions,staticWidth;
    const bool substeps;
    bool ready=false;
    enum Index { Input,Poses,Contacts,Changes,Reports,NpStatus,Scene,Source,Velocities,Refs,
                 Active,Bodies,Status,Rows,Cache,OldCache,Impulses,Count };
    Buffer buffers[Count];
    VkDeviceSize impulseBytes() const
    {
        static_assert(sizeof(PxFrictionPatch)==13*4,"GPU friction report");
        return ((PxU64(bucket.count)*(pointLimit+13)+3)/4)*16;
    }
    PxU32 previousPairs=0,previousPatches=0,previousBase=0;
    bool reserve(Index id,VkDeviceSize bytes,bool host=false)
    {
        Buffer& b=buffers[id];
        if(b.handle && b.size>=bytes) return true;
        Buffer tmp;
        VkDeviceSize capacity=PxMax<VkDeviceSize>(bytes,256);
        if(capacity<np.ctx.properties.limits.maxStorageBufferRange/2)
            capacity+=capacity/2;
        if(!tmp.create(np.ctx,capacity,host))
        {
            tmp.destroy(np.device);
            return false;
        }
        b.destroy(np.device);
        b=tmp;
        return true;
    }
    void fail(const char* phase,PxU32 status=0)
    {
        if(hasBroadPhaseError(bp)) return;
        failScene(bp);
        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR,PX_FL,
            "Vulkan scene failed at %s (status %u). Refusing CPU substitution.",phase,status);
    }
    bool collide();
    bool solve();
public:
    SceneDynamics(PxsContext& low,IG::SimpleIslandManager& islands,Cm::VirtualAllocatorCallback& allocator,
                  Bp::BroadPhase& broad,const PxSceneDesc& desc,PxU64 id)
        : Dy::Context(islands,allocator,allocator,low.getSimStats(),desc.maxBiasCoefficient,
                      desc.getTolerancesScale().length,id,desc.flags),
          ll(low),bp(broad),np(sceneDevice(bp)),solver(np.ctx),partition(islands),
          maxPartitions(desc.gpuMaxNumPartitions),staticWidth(desc.gpuMaxNumStaticPartitions),
          substeps(desc.flags & PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS)
    {
        mMaxSolverConstraintSize=0;
        mSimulationController=NULL;
    }
    ~SceneDynamics() override
    {
        for(PxU32 i=0;i<Count;++i) buffers[i].destroy(np.device);
    }
    void destroy() override { PX_DELETE_THIS; }
    void setSimulationController(PxsSimulationController* c) override { mSimulationController=c; }
    PxSolverType::Enum getSolverType() const override { return PxSolverType::eTGS; }
    void mergeResults() override {}
    void runNphase(PxsContactManagers& managers) override
    {
        if(hasBroadPhaseError(bp)) return;
        if(!ready)
        {
            ready=np.init() && solver.init();
            if(!ready) { fail("pipeline creation"); return; }
        }
        bucket={managers.mContactManagerMapping.begin(),managers.mOutputContactManagers.begin(),
                managers.mContactManagerMapping.size()};
        if(!collide()) fail("discrete narrow phase");
    }
    void update(Cm::FlushPool&,PxBaseTask*,PxBaseTask*,PxBaseTask*,PxvNphaseImplementationContext*,
                PxU32,PxU32,PxReal dt,const PxVec3& gravity,Cm::PinnableBitMap&) override
    {
        if(hasBroadPhaseError(bp)) return;
        mDt=dt;
        mInvDt=1.f/dt;
        mGravity=gravity;
        if(!ready || !solve()) fail("TGS island");
    }
};

bool SceneDynamics::collide()
{
    const PxU32 n=bucket.count;
    const PxU32 materials=n ? ll.getMaterialManager()->getMaxSize() : 0;
    const PxU64 bytes=PxU64(n)*(sizeof(PrimitivePair)+2*sizeof(PrimitiveShape))+
                      PxU64(materials)*sizeof(PrimitiveMaterial)+((PxU64(n)+1)/2)*16;
    PrimitiveStream stream={buffers[Input],buffers[Poses],buffers[Contacts],buffers[NpStatus],
        n,n*2,materials,n*2,0,&buffers[Changes],&buffers[Reports],true,previousPairs};
    static_assert(PxGeometryType::eCONVEXMESH==5,"convex shader type");
    hulls.clear();
    PxU64 instances=0;
    for(PxU32 i=0;i<n;++i)
    {
        const PxcNpWorkUnit& u=bucket.managers[i]->getWorkUnit();
        const PxU32 a=u.getGeomType0(),b=u.getGeomType1();
        if(a!=PxGeometryType::eCONVEXMESH && b!=PxGeometryType::eCONVEXMESH) continue;
        const PxU32 other=a==PxGeometryType::eCONVEXMESH ? b : a;
        if(other==PxGeometryType::eBOX || other==PxGeometryType::eCONVEXMESH)
            ++stream.polyPairs;
        else if(other!=PxGeometryType::ePLANE && other!=PxGeometryType::eSPHERE && other!=PxGeometryType::eCAPSULE)
        {
            fail("unsupported convex mesh pair",i);
            return false;
        }
        for(PxU32 side=0;side<2;++side)
        {
            if((side ? b : a)!=PxGeometryType::eCONVEXMESH) continue;
            const PxsShapeCore& core=*(side ? u.getShapeCore1() : u.getShapeCore0());
            if(!hulls.collect(static_cast<const PxConvexMeshGeometry&>(core.mGeometry.getGeometry())))
            {
                fail("incompatible convex hull or allocation failure",i);
                return false;
            }
            ++instances;
        }
        ++stream.hullPairs;
    }
    const PxU64 records=PxU64(hulls.size())+instances;
    const PxU64 inputBytes=bytes+records*sizeof(HullRecord);
    if(inputBytes>np.ctx.properties.limits.maxStorageBufferRange) return false;
    stream.hullRecords=PxU32(records);
    stream.pcmPairs=stream.hullPairs;
    if(!reserve(Input,inputBytes,true) || !reserve(Poses,PxU64(n)*2*sizeof(PrimitiveTransform),true) ||
       !reserve(Changes,ContactChanges::bytes(n),true)) return false;
    pointLimit=stream.pcmPairs ? 6 : 2;
    HullRecord* geometry=reinterpret_cast<HullRecord*>(static_cast<PxU8*>(buffers[Input].mapped)+bytes);
    hulls.copyTo(geometry);
    PxU32 rotation=hulls.size();
    PrimitivePair* pairs=static_cast<PrimitivePair*>(buffers[Input].mapped);
    PrimitiveShape* shapes=reinterpret_cast<PrimitiveShape*>(pairs+n);
    PrimitiveMaterial* mats=reinterpret_cast<PrimitiveMaterial*>(shapes+2*n);
    PrimitiveRemap* remap=reinterpret_cast<PrimitiveRemap*>(mats+materials);
    PrimitiveTransform* transforms=static_cast<PrimitiveTransform*>(buffers[Poses].mapped);
    for(PxU32 i=0;i<n;++i)
    {
        const PxsContactManager& cm=*bucket.managers[i];
        const PxcNpWorkUnit& u=cm.getWorkUnit();
        if((u.mFlags&(PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT|PxcNpWorkUnitFlag::eFORCE_THRESHOLD)) ||
           !(u.mFlags&PxcNpWorkUnitFlag::eDETECT_DISCRETE_CONTACT))
        {
            fail("unsupported contact flags",u.mFlags);
            return false;
        }
        if(u.getGeomType0()==PxGeometryType::eBOX && u.getGeomType1()==PxGeometryType::eBOX) pointLimit=6;
        const PxU32 lo=PxMin(u.getGeomType0(),u.getGeomType1()),hi=PxMax(u.getGeomType0(),u.getGeomType1());
        if(hi==PxGeometryType::eBOX && (lo==PxGeometryType::ePLANE || lo==PxGeometryType::eCAPSULE))
        {
            ++stream.pcmPairs;
            pointLimit=6;
        }
        pairs[i]={2*i,2*i+1,2*i,2*i+1};
        for(PxU32 j=0;j<2;++j)
        {
            const PxU32 idx=2*i+j,t=j ? u.mTransformCache1 : u.mTransformCache0;
            const PxsShapeCore& core=*(j ? u.getShapeCore1() : u.getShapeCore0());
            if(!packShape(shapes[idx],core) || core.mMaterialIndex>=materials) return false;
            if(shapes[idx].type==PxGeometryType::eCONVEXMESH &&
               !hulls.instance(shapes[idx],static_cast<const PxConvexMeshGeometry&>(core.mGeometry.getGeometry()),
                               geometry,rotation++)) return false;
            const PxTransform& pose=ll.getTransformCache().getTransformCache(t).transform;
            transforms[idx]={pack(pose.q),pack(pose.p,ll.getContactDistances()[t])};
            const PxsMaterialCore& m=*ll.getMaterialManager()->getMaterial(core.mMaterialIndex);
            mats[core.mMaterialIndex]={m.dynamicFriction,m.staticFriction,m.restitution,m.damping,
                PxU32(m.flags),m.fricCombineMode,m.restCombineMode,m.dampingCombineMode};
        }
        const PxsContactManagerOutput& out=bucket.outputs[i];
        const History h=History::read(out);
        const PxI32 touch=(out.statusFlag&PxsContactManagerStatusFlag::eHAS_TOUCH) ? 1 :
                          (out.statusFlag&PxsContactManagerStatusFlag::eHAS_NO_TOUCH) ? -1 : 0;
        remap[i]={h.contact-1,h.contact ? 0 : ContactEvents::initialState(cm,touch,out.nbPatches)};
    }
    stream.pointLimit=pointLimit;
    stream.previousPcmPairs=stream.pcmPairs ? previousPcmPairs : 0;
    stream.lengthScale=getLengthScale();
    if(!reserve(NpStatus,stream.statusBytes(),true)) return false;
    if(!reserve(Reports,ContactChanges::reportBytes(n,pointLimit),true) || !reserve(Impulses,impulseBytes(),true)) return false;
    const PxU64 contactBytes=stream.contactBytes();
    Buffer old;
    if(buffers[Contacts].size<contactBytes)
        PxSwap(old,buffers[Contacts]);
    bool ok=reserve(Contacts,contactBytes) && np.begin();
    if(ok && old.handle && previousPairs)
    {
        makeVisible(np.cmd);
        const PxU64 keep=primitiveContactBytes(previousPairs,stream.previousPcmPairs ? 6 : 2,stream.previousPcmPairs);
        const VkBufferCopy copy={0,0,keep};
        vkCmdCopyBuffer(np.cmd,old.handle,buffers[Contacts].handle,1,&copy);
    }
    ok=ok && np.record(np.cmd,stream) && np.finish();
    old.destroy(np.device);
    if(!ok) return false;
    const PxU32 status=*static_cast<PxU32*>(buffers[NpStatus].mapped);
    if(status) { fail("primitive generation",status); return false; }
    const ContactChangeHeader& header=*static_cast<ContactChangeHeader*>(buffers[Changes].mapped);
    const ContactBucket packet={&header,buffers[Changes].size,bucket.managers,n,NULL,pointLimit};
    PxReal* forces=static_cast<PxReal*>(buffers[Impulses].mapped);
    if(n) PxMemZero(forces,size_t(impulseBytes()));
    if(!ContactEvents::bindReports(header,packet.bytes,static_cast<PxU8*>(buffers[Reports].mapped),
           buffers[Reports].size,forces,pointLimit*n,bucket.outputs,n,pointLimit)) return false;
    PxcNpThreadContext* thread=ll.getNpThreadContext();
    if(!thread) return false;
    ok=events.publish(&packet,1,*thread);
    thread->mMaxPatches=header.active ? 1u : 0u;
    for(PxU32 i=0;i<n;++i)
    {
        PxsContactManagerOutput& out=bucket.outputs[i];
        out.frictionPatches=out.nbPatches ? reinterpret_cast<PxU8*>(forces+pointLimit*n+13*i) : NULL;
        History h=History::read(out);
        h.contact=i+1;
        if(!out.nbPatches) h.friction=0;
        h.write(out);
#if PX_ENABLE_SIM_STATS
        const PxcNpWorkUnit& u=bucket.managers[i]->getWorkUnit();
        const PxU32 a=u.getGeomType0(),b=u.getGeomType1();
        ++thread->mDiscreteContactPairs[PxMin(a,b)][PxMax(a,b)];
        thread->mNbDiscreteContactPairsWithContacts+=out.nbPatches;
#endif
    }
    ll.putNpThreadContext(thread);
    previousPairs=n;
    previousPcmPairs=stream.pcmPairs;
    return ok;
}

PxsRigidBody& bodyAt(const IG::IslandSim& sim,PxU32 node)
{
    return *static_cast<PxsRigidBody*>(sim.getObject(PxNodeIndex(node),IG::Node::eRIGID_BODY_TYPE));
}

void packBody(TgsBodySim& dst,const PxsRigidBody& b,const PxsRigidBodyExternalAcceleration& ext)
{
    const PxsBodyCore& c=b.getCore();
    dst.linearMass=pack(c.linearVelocity,c.inverseMass);
    dst.angularClamp=pack(c.angularVelocity,c.maxPenBias);
    dst.limitsDamping={c.maxLinearVelocitySq,c.maxAngularVelocitySq,c.linearDamping,c.angularDamping};
    dst.inverseInertiaThreshold=pack(c.inverseInertia,c.contactReportThreshold);
    dst.sleepLinearFreeze=pack(b.mSleepLinVelAcc,b.mFreezeCount);
    dst.sleepAngularScale=pack(b.mSleepAngVelAcc,b.mAccelScale);
    dst.thresholds={c.freezeThreshold,c.wakeCounter,c.sleepThreshold,0};
    dst.rotation=pack(c.body2World.q);
    dst.position=pack(c.body2World.p);
    dst.actorRotation=pack(c.getBody2Actor().q);
    dst.actorPositionImpulse=pack(c.getBody2Actor().p,c.maxContactImpulse);
    dst.articulation=PX_MAX_U32;
    dst.flags=b.mInternalFlags&PxsRigidBody::eSLEEPING_FLAGS;
    if(c.mFlags&PxRigidBodyFlag::eENABLE_SPECULATIVE_CCD) dst.flags|=PxsRigidBody::eSPECULATIVE_CCD_GPU;
    if(c.mFlags&PxRigidBodyFlag::eENABLE_GYROSCOPIC_FORCES) dst.flags|=PxsRigidBody::eENABLE_GYROSCOPIC_GPU;
    if(c.mFlags&PxRigidBodyFlag::eRETAIN_ACCELERATIONS) dst.flags|=PxsRigidBody::eRETAIN_ACCELERATION_GPU;
    dst.locks=c.lockFlags;
    dst.disableGravity=c.disableGravity;
    dst.slop=c.offsetSlop;
    dst.externalLinear=pack(ext.linearAcceleration);
    dst.externalAngular=pack(ext.angularAcceleration);
}

void commitBody(PxsRigidBody& b,const TgsBodySim& src)
{
    // Sc::Scene::afterIntegration restores this pose on island deactivation.
    b.saveLastCCDTransform();
    PxsBodyCore& c=b.getCore();
    c.linearVelocity=unpack(src.linearMass);
    c.angularVelocity=unpack(src.angularClamp);
    c.body2World.p=unpack(src.position);
    const TgsVector q=src.rotation;
    c.body2World.q=PxQuat(q.x,q.y,q.z,q.w);
    b.mSleepLinVelAcc=unpack(src.sleepLinearFreeze);
    b.mSleepAngVelAcc=unpack(src.sleepAngularScale);
    b.mFreezeCount=src.sleepLinearFreeze.w;
    b.mAccelScale=src.sleepAngularScale.w;
    c.solverWakeCounter=src.thresholds.y;
    b.mInternalFlags=PxU16((b.mInternalFlags&~PxsRigidBody::eSLEEPING_FLAGS)|
                          (src.flags&PxsRigidBody::eSLEEPING_FLAGS));
}

void makeVisible(VkCommandBuffer cmd)
{
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT|
                          VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    const VkPipelineStageFlags stages=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT;
    vkCmdPipelineBarrier(cmd,stages,stages,0,1,&barrier,0,NULL,0,NULL);
}

bool SceneDynamics::solve()
{
    const IG::IslandSim& sim=mIslandManager.getAccurateIslandSim();
    for(PxU32 t=IG::Node::eARTICULATION_TYPE;t<IG::Node::eTYPE_COUNT;++t)
        if(sim.getNbActiveNodes(IG::Node::NodeType(t))) { fail("unsupported node",t); return false; }
    for(PxU32 t=IG::Edge::eCONSTRAINT;t<IG::Edge::eEDGE_TYPE_COUNT;++t)
        if(sim.getNbActiveEdges(IG::Edge::EdgeType(t))) { fail("unsupported constraint",t); return false; }
    if(!partition.update(events,&bucket,1) || !partition.plan(plan,maxPartitions))
    {
        fail("contact partition");
        return false;
    }
    const PxU32 n=sim.getNbActiveNodes(IG::Node::eRIGID_BODY_TYPE),start=1+sim.getNbActiveKinematics();
    const PxU32 total=n+start,capacity=sim.getNbNodes(),entries=plan.count()+partition.staticCount();
    if(!n)
    {
        previousPatches=0;
        for(PxU32 i=0;i<bucket.count;++i) History{i+1,0}.write(bucket.outputs[i]);
        return entries==0;
    }
    const PxU64 spans=PxU64(n)*plan.slabs();
    const PxU64 base=PxU64(plan.batches())*192,output=base+96*((spans+31)/32);
    if(output>PX_MAX_U32 || entries>bucket.count || entries>PX_MAX_U32/(pointLimit+5)) return false;
    PxU32 lanes=1;
    while(lanes<plan.slabs() && lanes<32) lanes*=2;
    const AverageParams p={n,start,0,plan.slabs(),PxU32(base),PxU32(output),lanes};
    const ContactStream stream={buffers[Rows],(pointLimit+5)*entries,plan.partitions(),plan.ends(),partition.staticCount(),staticWidth};
    const PxU32 patches=PxU32(stream.patches(p));
    const PxU64 sourceBytes=PxU64(total)*sizeof(TgsPrepBody)+PxU64(entries)*(sizeof(TgsManifold)+pointLimit*sizeof(TgsPoint))+
                            ((PxU64(entries)+3)/4)*16;
    const PxU64 forceOffset=(PxU64(previousPatches)+patches)*sizeof(TgsFrictionCache);
    const PxU64 forceBytes=impulseBytes();
    if(!reserve(Scene,FrameStream::bytes(capacity,total),true) || !reserve(Source,sourceBytes,true) ||
       !reserve(Velocities,(output+3*PxU64(total))*16) || !reserve(Refs,spans*4) ||
       !reserve(Active,PxU64(total)*((p.slabs+31)/32)*4) || !reserve(Bodies,PxU64(total)*sizeof(TgsBodyData)) ||
       (entries && (!reserve(Rows,PxU64(patches)*sizeof(TgsContactPatch)+PxU64(stream.rows)*sizeof(TgsContactRow)) ||
                   !reserve(Cache,forceOffset+forceBytes)))) return false;
    const FrameStream frame={buffers[Scene],buffers[Source],capacity,mDt,substeps,mEnableStabilization,true};
    TgsBodySim* sims=static_cast<TgsBodySim*>(frame.scene.mapped);
    TgsNode* nodes=reinterpret_cast<TgsNode*>(sims+capacity);
    TgsBodySlot* slots=reinterpret_cast<TgsBodySlot*>(nodes+capacity);
    if(!partition.gather(slots,total,start,n)) return false;
    TgsPrepBody* frames=static_cast<TgsPrepBody*>(frame.frames.mapped);
    PxMemZero(frames,start*sizeof(TgsPrepBody));
    frames[0].rotation.w=1;
    frames[0].maxImpulse=PX_MAX_F32;
    frames[0].angularClamp.w=-PX_MAX_F32;
    PxU32 pos=0,vel=0;
    for(PxU32 i=1;i<total;++i)
    {
        const PxU32 node=slots[i].node;
        const PxsRigidBody& b=bodyAt(sim,node);
        const PxsBodyCore& c=b.getCore();
        if(i<start)
        {
            frames[i].position=pack(c.body2World.p);
            frames[i].rotation=pack(c.body2World.q);
            frames[i].linearMass=pack(c.linearVelocity);
            frames[i].angularClamp=pack(c.angularVelocity,c.maxPenBias);
            frames[i].maxImpulse=c.maxContactImpulse;
            frames[i].slop=c.offsetSlop;
            frames[i].kinematic=1;
        }
        else
        {
            pos=PxMax(pos,PxU32(c.solverIterationCounts)&255u);
            vel=PxMax(vel,PxU32(c.solverIterationCounts)>>8);
            packBody(sims[node],b,node<mRigidExternalAccelerations.mArraySize ?
                     mRigidExternalAccelerations.get(node) : PxsRigidBodyExternalAcceleration());
        }
    }
    if(!pos) return false;
    TgsManifold* manifolds=reinterpret_cast<TgsManifold*>(frames+total);
    PxU32* indices=reinterpret_cast<PxU32*>(reinterpret_cast<TgsPoint*>(manifolds+entries)+pointLimit*entries);
    PxU32 used=0;
    const IG::GPUExternalData& graph=*sim.mGpuData;
    for(PxU32 i=0;i<bucket.count;++i)
    {
        const PxcNpWorkUnit& u=bucket.managers[i]->getWorkUnit();
        if(!bucket.outputs[i].nbPatches || (u.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE)) continue;
        if(u.mEdgeIndex>=graph.mFirstPartitionEdges.size()) return false;
        const PartitionEdge* edge=graph.getFirstPartitionEdge(u.mEdgeIndex);
        if(!edge) continue;
        TgsManifold m={};
        if(used>=entries || edge->mNextPatch ||
           !partition.route(*edge,partition.solverIndices(),partition.nodeCount(),start,n,m) || m.manager!=i)
        {
            fail("manifold routing",i);
            return false;
        }
        const History h=History::read(bucket.outputs[i]);
        m.firstRow=m.writeback=PX_MAX_U32;
        m.patchIndex=i;
        m.firstPrevious=used;
        m.previousCount=PxU32(h.friction!=0);
        indices[used]=h.friction-1;
        manifolds[used++]=m;
    }
    if(used!=entries) { fail("incomplete contact list",used); return false; }
    Dy::BiasCoefficientCollection bias;
    bias.set(true,true,pos);
    const float step=mDt/float(pos);
    const PrimitiveRange range={buffers[Contacts],buffers[Changes],bucket.count,0,entries,0,true,0,pointLimit};
    const PrepStream prep={buffers[Source],buffers[Cache],pointLimit*entries,entries,0,previousPatches,previousPatches,
        pointLimit*bucket.count,bucket.count,mDt,1.f/step,getBounceThreshold(),getFrictionOffsetThreshold(),getCorrelationDistance(),
        bias.rigidContact,&plan,&range};
    const ContactStream* cs=entries ? &stream : NULL;
    const PrepStream* raw=entries ? &prep : NULL;
    if(!reserve(Status,TgsBodies::statusBytes(p,cs,raw),true) || !solver.begin()) return false;
    makeVisible(solver.cmd);
    vkCmdFillBuffer(solver.cmd,buffers[Active].handle,0,VK_WHOLE_SIZE,0);
    if(!entries) vkCmdFillBuffer(solver.cmd,buffers[Refs].handle,0,VK_WHOLE_SIZE,PX_MAX_U32);
    else
    {
        if(previousPatches)
        {
            const VkBufferCopy copy={PxU64(previousBase)*sizeof(TgsFrictionCache),0,
                                     PxU64(previousPatches)*sizeof(TgsFrictionCache)};
            vkCmdCopyBuffer(solver.cmd,buffers[OldCache].handle,buffers[Cache].handle,1,&copy);
        }
        vkCmdFillBuffer(solver.cmd,buffers[Cache].handle,forceOffset,forceBytes,0);
    }
    makeVisible(solver.cmd);
    if(!solver.initialize(p,buffers[Velocities],buffers[Refs],buffers[Active],buffers[Bodies],buffers[Status],
                          pack(mGravity,step),mInvDt,cs,raw,&frame) ||
       !solver.solveContactIsland(pos,vel,substeps)) return false;
    if(entries)
    {
        makeVisible(solver.cmd);
        const VkBufferCopy copy={forceOffset,0,forceBytes};
        vkCmdCopyBuffer(solver.cmd,buffers[Cache].handle,buffers[Impulses].handle,1,&copy);
    }
    if(!solver.finish()) return false;
    const PxU32* status=static_cast<PxU32*>(buffers[Status].mapped);
    if(*status) { fail("TGS device validation",*status); return false; }
    // The device assigns padded lane IDs. Keep the cache itself on device,
    // and use the returned permutation for next frame's history references.
    for(PxU32 i=0;i<bucket.count;++i) History{i+1,0}.write(bucket.outputs[i]);
    if(entries)
    {
        const PxU32* routes=status+TgsBodies::rowCountOffset(p,stream,prep)/4+1;
        PxU32 routed=0;
        for(PxU32 lane=0;lane<patches;++lane)
        {
            const PxU32 index=routes[3*lane];
            if(!index) continue;
            if(index>entries) return false;
            const PxU32 manager=manifolds[index-1].manager;
            History{manager+1,lane+1}.write(bucket.outputs[manager]);
            ++routed;
        }
        if(routed!=entries) return false;
        PxSwap(buffers[OldCache],buffers[Cache]);
    }
    previousBase=previousPatches;
    previousPatches=patches;
    for(PxU32 i=start;i<total;++i) commitBody(bodyAt(sim,slots[i].node),sims[slots[i].node]);
    return true;
}
}

Dy::Context* createSceneDynamics(PxsContext& ll,PxvNphaseImplementationFallback& registry,
                                IG::SimpleIslandManager& islands,Cm::VirtualAllocatorCallback& allocator,
                                Bp::BroadPhase& bp,const PxSceneDesc& desc,PxU64 id)
{
    SceneDynamics* scene=PX_NEW(SceneDynamics)(ll,islands,allocator,bp,desc,id);
    static_cast<PxsNphaseImplementationContext&>(registry).mBatch=scene;
    return scene;
}
} }
