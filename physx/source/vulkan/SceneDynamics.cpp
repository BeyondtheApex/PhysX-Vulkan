// SPDX-License-Identifier: Apache-2.0
#include "SceneDynamics.h"
#include "BroadPhase.h"
#include "PrimitiveNphase.h"
#include "ConvexHull.h"
#include "GuBounds.h"
#include "SceneMeshes.h"
#include "PxContact.h"
#include <cstring>
#include "RigidPartition.h"
#include "TgsBodies.h"
#include "ForceThreshold.h"
#include "DyThresholdTable.h"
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

bool isSurface(PxU32 type) { return type==PxGeometryType::eTRIANGLEMESH || type==PxGeometryType::eHEIGHTFIELD; }
PxRefCounted* surfaceData(const PxGeometry& g)
{
    if(g.getType()==PxGeometryType::eHEIGHTFIELD) return static_cast<const PxHeightFieldGeometry&>(g).heightField;
    return static_cast<const PxTriangleMeshGeometry&>(g).triangleMesh;
}
void makeVisible(VkCommandBuffer cmd);

class SceneDynamics final : public Dy::Context,public PxsBatchNphase
{
    PxsContext& ll;
    Bp::BroadPhase& bp;
    PrimitiveNphase np;
    ConvexHulls hulls;
    MeshMidphase mesh;
    SceneMeshes geometryCache;
    struct Group
    {
        PxArray<PxU32> slots;
        PxArray<PxsContactManager*> managers;
        PxU32 size() const { return slots.size(); }
        bool reset(PxU32 count)
        {
            slots.clear();
            managers.clear();
            return slots.reserve(count) && managers.reserve(count);
        }
        void add(PxU32 slot,PxsContactManager* cm)
        {
            slots.pushBack(slot);
            managers.pushBack(cm);
        }
    } primitives,meshes;
    // Stable work-unit indices and transient solver patch slots are separate.
    static constexpr PxU32 meshTag=0x80000000u;
    // Zero means no event. The other states also detect duplicate GPU outputs.
    enum ThresholdState : PxU32 { NoEvent, Below, Above };
    struct Lanes { PxU32 id[4]; ThresholdState threshold; };
    ForceThreshold thresholds;
    bool thresholdsReady=false;
    PxArray<ThresholdJob> thresholdJobs;
    PxArray<PxU32> firstSolver;
    PxArray<Lanes> history[2];
    PxU32 historyIndex=0;
    PxU32 solverSlots() const { return primitives.size()+4*meshes.size(); }
    bool meshReady=false;
    MeshHistory previousMesh;
    PxU32 meshCapacity=0;
    PxArray<MeshQuery> oldQueries;
    struct ImpulseParams { PxU32 pairs,rowSize,firstState,firstForce,firstReport,reportWords; };
    ComputePass meshForces;
    TgsBodies solver;
    RigidPartition partition;
    TgsPartitionPlan plan;
    ContactEvents events;
    PartitionBucket bucket={};
    PxU32 pointLimit=2,previousPcmPairs=0;
    const PxU32 maxPartitions,staticWidth;
    const bool substeps;
    const bool reportAccelerations;
    const TgsNode* reportNodes=nullptr;
    PxU32 reportCapacity=0,reportStart=0,reportEnd=0;
    bool reportsReady=false;
    bool ready=false;
    enum Index { Input,Poses,Contacts,Changes,Reports,NpStatus,Scene,Source,Velocities,Refs,
                 Active,Bodies,Status,Rows,Cache,OldCache,Impulses,ThresholdWork,ThresholdPacket,
                 MeshGeometry,MeshUpload,MeshQueries,MeshMaterials,MeshScratch,MeshReadback,MeshOutput,OldMesh,MeshChanges,Count };
    Buffer buffers[Count];
    VkDeviceSize impulseBytes() const
    {
        static_assert(sizeof(PxFrictionPatch)==13*4,"GPU friction report");
        return ((PxU64(solverSlots())*(pointLimit+13)+3)/4)*16;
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
        if(!tmp.create(np.ctx,capacity,host,id==MeshScratch))
        {
            tmp.destroy(np.device);
            return false;
        }
        // Inactive nodes need their last integrated velocities for exactly one
        // step after deactivation. Keep the sparse prefix when growing.
        if(id==Scene && reportCapacity)
            PxMemCopy(tmp.mapped,b.mapped,sizeof(TgsBodySim)*reportCapacity);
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
    bool collideMeshes(PxU32 materials);
    bool bindMeshes();
    static PxU32 seed(const PxsContactManager& cm,const PxsContactManagerOutput& out)
    {
        const PxI32 touch=(out.statusFlag&PxsContactManagerStatusFlag::eHAS_TOUCH) ? 1 :
                          (out.statusFlag&PxsContactManagerStatusFlag::eHAS_NO_TOUCH) ? -1 : 0;
        return ContactEvents::initialState(cm,touch,out.nbPatches);
    }
    bool solve();
public:
    SceneDynamics(PxsContext& low,IG::SimpleIslandManager& islands,Cm::VirtualAllocatorCallback& allocator,
                  Bp::BroadPhase& broad,const PxSceneDesc& desc,PxU64 id)
        : Dy::Context(islands,allocator,allocator,low.getSimStats(),desc.maxBiasCoefficient,
                      desc.getTolerancesScale().length,id,desc.flags),
          ll(low),bp(broad),np(sceneDevice(bp)),thresholds(np.ctx),mesh(np.ctx),meshForces(np.ctx),solver(np.ctx),partition(islands),
          maxPartitions(desc.gpuMaxNumPartitions),staticWidth(desc.gpuMaxNumStaticPartitions),
          substeps(desc.flags & PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS),
          reportAccelerations(desc.flags & PxSceneFlag::eENABLE_BODY_ACCELERATIONS)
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
    void readAcceleration(PxU32 node,PxU32& lastNode,PxVec3& linear,PxVec3& angular) const
    {
        // A frame with no dynamic solve keeps the last published values.
        if(!reportsReady) { lastNode=PX_MAX_U32; return; }
        const PxU32 slot=node<reportCapacity ? reportNodes[node].solverIndex : PX_MAX_U32;
        const bool integrated=slot>=reportStart && slot<reportEnd;
        if(integrated || (node==lastNode && node<reportCapacity && slot==PX_MAX_U32))
        {
            linear=unpack(reportNodes[node].linearAcceleration);
            angular=unpack(reportNodes[node].angularAcceleration);
        }
        else linear=angular=PxVec3(0);
        lastNode=integrated ? node : PX_MAX_U32;
    }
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
        getForceChangedThresholdStream().clear();
        reportsReady=false;
        if(hasBroadPhaseError(bp)) return;
        mDt=dt;
        mInvDt=1.f/dt;
        mGravity=gravity;
        if(!ready || !solve()) fail("TGS island");
    }
};

bool SceneDynamics::collideMeshes(PxU32 materials)
{
    if(!geometryCache.prepare()) { fail("GPU mesh cooking data"); return false; }
    const PxU32 n=meshes.size();
    if(!n)
    {
        previousMesh={};
        oldQueries.clear();
        return true;
    }
    if(!meshReady)
    {
        static const PxU32 code[]={
#include "MeshImpulses.inl"
        };
        if(!mesh.init() || !meshForces.create(code,sizeof(code),sizeof(ImpulseParams),3)) return false;
        meshReady=true;
    }
    const VkDeviceSize bytes=VkDeviceSize(geometryCache.size())*sizeof(MeshRecord);
    bool changed=geometryCache.uploadBytes()!=0;
    if(changed)
    {
        if(!reserve(MeshGeometry,bytes) || !reserve(MeshUpload,geometryCache.uploadBytes(),true) ||
           !geometryCache.stage(buffers[MeshUpload].mapped)) return false;
    }
    if(!reserve(MeshQueries,PxU64(n)*sizeof(MeshQuery),true) ||
       !reserve(MeshMaterials,PxU64(materials)*sizeof(PrimitiveMaterial),true) ||
       !reserve(MeshChanges,ContactChanges::bytes(n),true)) return false;
    bool extended=false,polytopes=false;
    auto* queries=static_cast<MeshQuery*>(buffers[MeshQueries].mapped);
    auto* mats=static_cast<PrimitiveMaterial*>(buffers[MeshMaterials].mapped);
    for(PxU32 i=0;i<n;i++)
    {
        const auto& cm=*meshes.managers[i];
        const auto& u=cm.getWorkUnit();
        const bool flip=isSurface(u.getGeomType0());
        const auto& primitive=*(flip ? u.getShapeCore1() : u.getShapeCore0());
        const auto& surface=*(flip ? u.getShapeCore0() : u.getShapeCore1());
        const PxGeometry& geo=surface.mGeometry.getGeometry();
        auto* data=surfaceData(geo);
        const auto& shapeGeo=primitive.mGeometry.getGeometry();
        const bool capsule=shapeGeo.getType()==PxGeometryType::eCAPSULE;
        const bool box=shapeGeo.getType()==PxGeometryType::eBOX;
        const bool convex=shapeGeo.getType()==PxGeometryType::eCONVEXMESH;
        polytopes|=box || convex;
        extended|=capsule || polytopes;
        const float halfHeight=capsule ? static_cast<const PxCapsuleGeometry&>(shapeGeo).halfHeight : 0.f;
        const PxU32 a=flip ? u.mTransformCache1 : u.mTransformCache0;
        const PxU32 b=flip ? u.mTransformCache0 : u.mTransformCache1;
        const PxTransform& shape=ll.getTransformCache().getTransformCache(a).transform;
        const PxTransform& world=ll.getTransformCache().getTransformCache(b).transform;
        MeshQuery& q=queries[i];
        q={};
        PxU32 priorHull=0;
        float margin;
        PxBounds3 bounds;
        if(box || convex)
        {
            Gu::computeBounds(bounds,shapeGeo,shape,0.f,1.f);
            PxVec3 scale,extent;
            if(box)
            {
                q.hull=priorHull=PX_MAX_U32;
                q.polyRotation.w=1;
                extent=scale=static_cast<const PxBoxGeometry&>(shapeGeo).halfExtents;
            }
            else
            {
                const auto& g=static_cast<const PxConvexMeshGeometry&>(shapeGeo);
                const auto& h=static_cast<const Gu::ConvexMesh*>(g.convexMesh)->getHull();
                q.hull=geometryCache.base(g.convexMesh)+1;
                priorHull=geometryCache.previous(g.convexMesh)+1;
                q.polyRotation=pack(g.scale.rotation);
                scale=g.scale.scale;
                extent=h.mInternal.mInternalExtents.multiply(scale);
                const PxVec3 center=g.scale.transform(h.mCenterOfMass);
                PxMemCopy(q.localCenter,&center,sizeof(q.localCenter));
            }
            PxMemCopy(q.polyScale,&scale,sizeof(q.polyScale));
            margin=PxMin(0.25f*extent.minElement(),0.05f*getLengthScale());
        }
        else
        {
            margin=capsule ? static_cast<const PxCapsuleGeometry&>(shapeGeo).radius :
                             static_cast<const PxSphereGeometry&>(shapeGeo).radius;
            const PxVec3 ext=PxVec3(margin)+shape.q.getBasisVector0().abs()*halfHeight;
            bounds=PxBounds3(shape.p-ext,shape.p+ext);
        }
        q.minimum=pack(bounds.minimum,ll.getContactDistances()[a]);
        q.maximum=pack(bounds.maximum,ll.getContactDistances()[b]);
        q.shapePos=pack(shape.p,margin);
        q.shapeRotation=pack(shape.q);
        q.meshPos=pack(world.p,halfHeight);
        q.meshRotation=pack(world.q);
        if(geo.getType()==PxGeometryType::eHEIGHTFIELD)
        {
            const auto& hf=static_cast<const PxHeightFieldGeometry&>(geo);
            q.scale={hf.rowScale,hf.heightScale,hf.columnScale,
                     hf.heightField->getFlags().isSet(PxHeightFieldFlag::eNO_BOUNDARY_EDGES) ? 1.f : 0.f};
            q.scaleRotation.w=1;
        }
        else
        {
            const auto& scale=static_cast<const PxTriangleMeshGeometry&>(geo).scale;
            q.scale=pack(scale.scale);
            q.scaleRotation=pack(scale.rotation);
        }
        q.meshBase=geometryCache.base(data);
        q.manager=cm.getIndex();
        q.meshShape=b;
        q.flip=PxU32(flip);
        q.sphereMaterial=primitive.mMaterialIndex;
        q.meshMaterial=surface.mMaterialIndex;
        for(PxU32 j=0;j<2;j++)
        {
            const PxU32 id=j ? q.meshMaterial : q.sphereMaterial;
            if(id>=materials) return false;
            const PxsMaterialCore& mat=*ll.getMaterialManager()->getMaterial(id);
            mats[id]={mat.dynamicFriction,mat.staticFriction,mat.restitution,mat.damping,
                      PxU32(mat.flags),mat.fricCombineMode,mat.restCombineMode,mat.dampingCombineMode};
        }
        const auto& out=bucket.outputs[meshes.slots[i]];
        q.initialState=seed(cm,out);
        const PxU32 ref=History::read(out).contact;
        if(ref&meshTag)
        {
            const PxU32 slot=ref&~meshTag;
            if(!slot || slot>oldQueries.size()) return false;
            const MeshQuery& old=oldQueries[slot-1];
            if(old.manager==q.manager && old.meshBase==geometryCache.previous(data) && old.shapePos.w==margin &&
               old.hull==priorHull && (!convex || priorHull!=0) &&
               !std::memcmp(old.polyScale,q.polyScale,sizeof(q.polyScale)) &&
               !std::memcmp(&old.polyRotation,&q.polyRotation,sizeof(q.polyRotation)) &&
               old.meshPos.w==halfHeight &&
               !std::memcmp(&old.scale,&q.scale,sizeof(TgsVector)) &&
               !std::memcmp(&old.scaleRotation,&q.scaleRotation,sizeof(TgsVector)))
            {
                q.cacheSlot=slot;
                if(old.meshBase!=q.meshBase) q.previousBasePlusOne=old.meshBase+1;
            }
        }
    }
    // The capacity is a reservation, never a contact limit. A failed count
    // reports the exact demand without committing any output or history.
    const PxU64 limit=np.ctx.properties.limits.maxStorageBufferRange;
    const PxU64 fixed=PxU64(n)*(MeshStream::perPair(extended)+meshReportBytes(ll.getCreateAveragePoint()));
    if(fixed>limit) return false;
    const PxU32 available=PxU32((limit-fixed)/MeshStream::perCandidate(extended,polytopes));
    MeshStream stream={buffers[MeshGeometry],buffers[MeshQueries],buffers[MeshScratch],buffers[MeshOutput],
        geometryCache.size(),n,PxMin(available,PxMax(meshCapacity,8*n)),true,getLengthScale(),previousMesh,
        &buffers[MeshMaterials],materials,&buffers[MeshChanges],extended,polytopes,ll.getCreateAveragePoint()};
    if(!reserve(MeshReadback,sizeof(MeshStatus),true)) return false;
    for(;;)
    {
        if(!reserve(MeshScratch,stream.scratchBytes()) || !reserve(MeshOutput,stream.candidateBytes()) ||
           !mesh.begin()) return false;
        if(changed)
        {
            geometryCache.upload(mesh.cmd,buffers[MeshUpload].handle,buffers[MeshGeometry].handle);
            changed=false;
        }
        if(!mesh.record(mesh.cmd,stream)) return false;
        makeVisible(mesh.cmd);
        const VkBufferCopy readback={0,0,sizeof(MeshStatus)};
        vkCmdCopyBuffer(mesh.cmd,stream.scratch.handle,buffers[MeshReadback].handle,1,&readback);
        if(!mesh.finish()) return false;
        const auto& status=*static_cast<const MeshStatus*>(buffers[MeshReadback].mapped);
        if(!status.error) break;
        if(status.error!=4 || status.requiredHi || status.requiredLo<=stream.capacity || status.requiredLo>available)
        {
            fail("mesh traversal or contact capacity",status.error);
            return false;
        }
        stream.capacity=status.requiredLo;
    }
    if(!oldQueries.resize(n)) return false;
    PxMemCopy(oldQueries.begin(),queries,n*sizeof(MeshQuery));
    meshCapacity=stream.capacity;
    previousMesh=stream.history();
    PxSwap(buffers[MeshOutput],buffers[OldMesh]);
    previousMesh.buffer=&buffers[OldMesh];
    return true;
}

bool SceneDynamics::bindMeshes()
{
    const PxU32 n=meshes.size();
    if(!n) return true;
    const auto* data=static_cast<const PxU8*>(buffers[MeshChanges].mapped);
    const auto& header=*reinterpret_cast<const ContactChangeHeader*>(data);
    const auto* map=reinterpret_cast<const ContactLocation*>(data+ContactChanges::locationOffset(n));
    const bool padded=ll.getCreateAveragePoint();
    auto* reports=static_cast<PxU8*>(buffers[Reports].mapped)+ContactChanges::reportBytes(primitives.size(),pointLimit);
    if(header.status || header.pairs!=n || header.active>n) return false;
    PxU32 active=0,points=0;
    for(PxU32 i=0;i<n;i++)
    {
        const auto& loc=map[i];
        const PxU32 patches=(loc.state>>8)&255;
        if(patches>4 || patches>loc.count || loc.count>6*patches ||
           ((loc.state>>16)&3)!=(loc.count ? 2u : 1u)) return false;
        if(loc.count)
        {
            if(loc.patch!=active++ || loc.firstPoint!=points) return false;
            points+=loc.count;
        }
        PxsContactManagerOutput& out=bucket.outputs[meshes.slots[i]];
        PxMemCopy(&out.allflagsStart,&loc.state,sizeof(loc.state));
        PxU8* report=reports+PxU64(i)*meshReportBytes(padded);
        out.nbContacts=PxU16(loc.count+(padded ? patches : 0));
        out.contactPatches=loc.count ? report : NULL;
        out.contactPoints=loc.count ? report+offsetof(SphereReport,points) : NULL;
        out.contactForces=loc.count ? reinterpret_cast<PxReal*>(report+meshForcesOffset(padded)) : NULL;
    }
    return active==header.active && points==header.points;
}

bool SceneDynamics::collide()
{
    if(!primitives.reset(bucket.count) || !meshes.reset(bucket.count) || !firstSolver.resize(bucket.count)) return false;
    geometryCache.begin();
    for(PxU32 i=0;i<bucket.count;i++)
    {
        PxsContactManager* cm=bucket.managers[i];
        const PxcNpWorkUnit& u=cm->getWorkUnit();
        if((u.mFlags&PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT) ||
           !(u.mFlags&PxcNpWorkUnitFlag::eDETECT_DISCRETE_CONTACT))
        {
            fail("unsupported contact flags",u.mFlags);
            return false;
        }
        const bool flip=isSurface(u.getGeomType0());
        if(!flip && !isSurface(u.getGeomType1()))
        {
            firstSolver[i]=primitives.size();
            primitives.add(i,cm);
            continue;
        }
        const auto primitiveType=flip ? u.getGeomType1() : u.getGeomType0();
        if(primitiveType!=PxGeometryType::eSPHERE && primitiveType!=PxGeometryType::eCAPSULE &&
           primitiveType!=PxGeometryType::eBOX && primitiveType!=PxGeometryType::eCONVEXMESH)
        {
            fail("unsupported mesh or heightfield pair",i);
            return false;
        }
        const auto& core=*(flip ? u.getShapeCore0() : u.getShapeCore1());
        if(!geometryCache.collect(surfaceData(core.mGeometry.getGeometry()))) return false;
        if(primitiveType==PxGeometryType::eCONVEXMESH)
        {
            const auto& other=*(flip ? u.getShapeCore1() : u.getShapeCore0());
            const auto& g=static_cast<const PxConvexMeshGeometry&>(other.mGeometry.getGeometry());
            if(!geometryCache.collect(g.convexMesh)) return false;
        }
        meshes.add(i,cm);
    }
    if(PxU64(primitives.size())+4*PxU64(meshes.size())>PX_MAX_U32/24) return false;
    const PxU32 n=primitives.size();
    for(PxU32 i=0;i<meshes.size();i++) firstSolver[meshes.slots[i]]=n+4*i;
    const PxU32 materials=bucket.count ? ll.getMaterialManager()->getMaxSize() : 0;
    const PxU64 bytes=PxU64(n)*(sizeof(PrimitivePair)+2*sizeof(PrimitiveShape))+
                      PxU64(materials)*sizeof(PrimitiveMaterial)+((PxU64(n)+1)/2)*16;
    PrimitiveStream stream={buffers[Input],buffers[Poses],buffers[Contacts],buffers[NpStatus],
        n,n*2,materials,n*2,0,&buffers[Changes],&buffers[Reports],true,previousPairs};
    static_assert(PxGeometryType::eCONVEXMESH==5,"convex shader type");
    hulls.clear();
    PxU64 instances=0;
    for(PxU32 i=0;i<n;++i)
    {
        const PxcNpWorkUnit& u=primitives.managers[i]->getWorkUnit();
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
    pointLimit=stream.pcmPairs || meshes.size() ? 6 : 2;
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
        const PxsContactManager& cm=*primitives.managers[i];
        const PxcNpWorkUnit& u=cm.getWorkUnit();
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
        const PxsContactManagerOutput& out=bucket.outputs[primitives.slots[i]];
        const History h=History::read(out);
        const bool keep=h.contact && !(h.contact&meshTag);
        remap[i]={keep ? h.contact-1 : PX_MAX_U32,keep ? 0 : seed(cm,out)};
    }
    stream.pointLimit=pointLimit;
    stream.averagePoint=ll.getCreateAveragePoint();
    stream.previousPcmPairs=stream.pcmPairs ? previousPcmPairs : 0;
    stream.lengthScale=getLengthScale();
    if(!reserve(NpStatus,stream.statusBytes(),true)) return false;
    if(!reserve(Reports,ContactChanges::reportBytes(n,pointLimit)+PxU64(meshes.size())*meshReportBytes(ll.getCreateAveragePoint()),true) || !reserve(Impulses,impulseBytes(),true)) return false;
    if(!collideMeshes(materials)) return false;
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
    ok=ok && np.record(np.cmd,stream);
    if(ok && meshes.size())
    {
        makeVisible(np.cmd);
        const VkBufferCopy copy={previousMesh.offset+PxU64(meshes.size())*sizeof(SphereManifold),
            ContactChanges::reportBytes(n,pointLimit),PxU64(meshes.size())*meshReportBytes(ll.getCreateAveragePoint())};
        vkCmdCopyBuffer(np.cmd,buffers[OldMesh].handle,buffers[Reports].handle,1,&copy);
    }
    ok=ok && np.finish();
    old.destroy(np.device);
    if(!ok) return false;
    const PxU32 status=*static_cast<PxU32*>(buffers[NpStatus].mapped);
    if(status) { fail("primitive generation",status); return false; }
    const ContactChangeHeader& header=*static_cast<ContactChangeHeader*>(buffers[Changes].mapped);
    const ContactBucket packets[]={{&header,buffers[Changes].size,primitives.managers.begin(),n,NULL,pointLimit},
        {static_cast<ContactChangeHeader*>(buffers[MeshChanges].mapped),buffers[MeshChanges].size,
         meshes.managers.begin(),meshes.size(),NULL,24}};
    PxReal* forces=static_cast<PxReal*>(buffers[Impulses].mapped);
    if(solverSlots()) PxMemZero(forces,size_t(impulseBytes()));
    if(!ContactEvents::bindReports(header,packets[0].bytes,static_cast<PxU8*>(buffers[Reports].mapped),
           buffers[Reports].size,forces,pointLimit*n,bucket.outputs,n,pointLimit,primitives.slots.begin()) || !bindMeshes()) return false;
    PxcNpThreadContext* thread=ll.getNpThreadContext();
    if(!thread) return false;
    ok=events.publish(packets,meshes.size() ? 2u : 1u,*thread);
    thread->mMaxPatches=0;
    for(PxU32 i=0;i<bucket.count;++i)
    {
        PxsContactManagerOutput& out=bucket.outputs[i];
        const PxU32 slot=firstSolver[i];
        thread->mMaxPatches=PxMax(PxU32(thread->mMaxPatches),PxU32(out.nbPatches));
        out.frictionPatches=out.nbPatches ? reinterpret_cast<PxU8*>(forces+pointLimit*solverSlots()+13*slot) : NULL;
        History h=History::read(out);
        h.contact=slot<n ? slot+1 : meshTag|((slot-n)/4+1);
        if(!out.nbPatches) h.friction=0;
        h.write(out);
#if PX_ENABLE_SIM_STATS
        const PxcNpWorkUnit& u=bucket.managers[i]->getWorkUnit();
        const PxU32 a=u.getGeomType0(),b=u.getGeomType1();
        ++thread->mDiscreteContactPairs[PxMin(a,b)][PxMax(a,b)];
        thread->mNbDiscreteContactPairsWithContacts+=PxU32(out.nbPatches!=0);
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
    const PxU32 solverCount=solverSlots();
    if(!n)
    {
        previousPatches=0;
        for(PxU32 i=0;i<bucket.count;++i)
        {
            auto& out=bucket.outputs[i];
            History{History::read(out).contact,0}.write(out);
        }
        return entries==0;
    }
    const PxU64 spans=PxU64(n)*plan.slabs();
    const PxU64 base=PxU64(plan.batches())*192,output=base+96*((spans+31)/32);
    if(output>PX_MAX_U32 || entries>solverCount || entries>PX_MAX_U32/(pointLimit+5)) return false;
    PxU32 lanes=1;
    while(lanes<plan.slabs() && lanes<32) lanes*=2;
    const AverageParams p={n,start,0,plan.slabs(),PxU32(base),PxU32(output),lanes};
    const ContactStream stream={buffers[Rows],(pointLimit+5)*entries,plan.partitions(),plan.ends(),partition.staticCount(),staticWidth};
    const PxU32 patches=PxU32(stream.patches(p));
    const PxU32 historyWidth=meshes.size() ? 4u : 1u;
    const PxU32 indexCount=entries*historyWidth;
    const PxU64 sourceBytes=PxU64(total)*sizeof(TgsPrepBody)+PxU64(entries)*(sizeof(TgsManifold)+pointLimit*sizeof(TgsPoint))+
                            ((PxU64(indexCount)+3)/4)*16;
    const PxU64 forceOffset=(PxU64(previousPatches)+patches)*sizeof(TgsFrictionCache);
    const PxU64 forceBytes=impulseBytes();
    if(!reserve(Scene,FrameStream::bytes(capacity,total),true) || !reserve(Source,sourceBytes,true) ||
       !reserve(Velocities,(output+3*PxU64(total))*16) || !reserve(Refs,spans*4) ||
       !reserve(Active,PxU64(total)*((p.slabs+31)/32)*4) || !reserve(Bodies,PxU64(total)*sizeof(TgsBodyData)) ||
       (entries && (!reserve(Rows,PxU64(patches)*sizeof(TgsContactPatch)+PxU64(stream.rows)*sizeof(TgsContactRow)) ||
                   !reserve(Cache,forceOffset+forceBytes)))) return false;
    const FrameStream frame={buffers[Scene],buffers[Source],capacity,mDt,substeps,mEnableStabilization,true,reportAccelerations};
    TgsBodySim* sims=static_cast<TgsBodySim*>(frame.scene.mapped);
    if(reportAccelerations && capacity>reportCapacity)
        PxMemZero(sims+reportCapacity,(capacity-reportCapacity)*sizeof(TgsBodySim));
    TgsNode* nodes=reinterpret_cast<TgsNode*>(sims+capacity);
    TgsBodySlot* slots=reinterpret_cast<TgsBodySlot*>(nodes+capacity);
    if(!partition.gather(slots,total,start,n)) return false;
    TgsPrepBody* frames=static_cast<TgsPrepBody*>(frame.frames.mapped);
    PxMemZero(frames,start*sizeof(TgsPrepBody));
    slots[0].reportThreshold=PX_MAX_F32;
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
            slots[i].reportThreshold=c.contactReportThreshold;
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
    const auto& previous=history[historyIndex];
    auto& next=history[historyIndex^1];
    thresholdJobs.clear();
    if(!next.resize(bucket.count)) return false;
    if(bucket.count) PxMemZero(next.begin(),size_t(bucket.count)*sizeof(Lanes));
    for(PxU32 i=0;i<bucket.count;++i)
    {
        const PxcNpWorkUnit& u=bucket.managers[i]->getWorkUnit();
        const auto& out=bucket.outputs[i];
        if(!out.nbPatches || (u.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE)) continue;
        if(u.mEdgeIndex>=graph.mFirstPartitionEdges.size()) return false;
        const PartitionEdge* edge=graph.getFirstPartitionEdge(u.mEdgeIndex);
        if(!edge) continue;
        const History h=History::read(out);
        if(h.friction>previous.size()) return false;
        const PxU32 first=firstSolver[i];
        const bool isMesh=first>=primitives.size();
        if(out.nbPatches>(isMesh ? 4 : 1)) return false;
        if(u.mFlags&PxcNpWorkUnitFlag::eFORCE_THRESHOLD)
        {
            if(!bucket.managers[i]->getShapeInteraction() ||
               (thresholdJobs.size()==thresholdJobs.capacity() &&
                !thresholdJobs.reserve(PxMax(16u,2*thresholdJobs.size())))) return false;
            // On reactivation a new manager can still own a previously
            // exceeded ShapeInteraction. Let Sc reconcile its existing flags.
            const bool prior=!h.friction || previous[h.friction-1].threshold==Above;
            thresholdJobs.pushBack({used,out.nbPatches,i,PxU32(prior)});
        }
        // RigidPartition prepends each new patch to the edge list.
        for(PxU32 k=out.nbPatches;k;--k)
        {
            TgsManifold m={};
            if(!edge || used>=entries ||
               !partition.route(*edge,partition.solverIndices(),partition.nodeCount(),start,n,m) || m.manager!=i)
            {
                fail("manifold routing",i);
                return false;
            }
            m.firstRow=m.writeback=PX_MAX_U32;
            m.patchIndex=m.manager=first+k-1;
            if(isMesh)
            {
                m.count=out.nbPatches;
                m.firstPoint=out.nbContacts-(ll.getCreateAveragePoint() ? out.nbPatches : 0);
            }
            m.firstPrevious=used*historyWidth;
            if(h.friction)
            {
                const auto& old=previous[h.friction-1];
                for(PxU32 j=0;j<historyWidth;j++)
                    if(old.id[j]) indices[m.firstPrevious+m.previousCount++]=old.id[j]-1;
            }
            manifolds[used++]=m;
            edge=edge->mNextPatch;
        }
        if(edge) return false;
    }
    if(used!=entries) { fail("incomplete contact list",used); return false; }
    const PxU32 jobs=thresholdJobs.size();
    const ThresholdStream limits={buffers[Scene],buffers[Source],buffers[Cache],buffers[ThresholdWork],
        buffers[ThresholdPacket],capacity,total,entries,bucket.count,jobs,pointLimit*solverCount,forceOffset,mDt};
    if(jobs)
    {
        if(!thresholdsReady) thresholdsReady=thresholds.init();
        if(!thresholdsReady || !reserve(ThresholdWork,limits.scratchBytes(jobs)) ||
           !reserve(ThresholdPacket,limits.packetBytes(jobs),true) ||
           !getForceChangedThresholdStream().reserve(jobs)) return false;
        PxMemCopy(limits.packet.mapped,thresholdJobs.begin(),sizeof(ThresholdJob)*jobs);
    }
    Dy::BiasCoefficientCollection bias;
    bias.set(true,true,pos);
    const float step=mDt/float(pos);
    const PrimitiveRange range={buffers[meshes.size() ? Reports : Contacts],buffers[Changes],solverCount,
        0,entries,0,true,0,pointLimit,meshes.size(),ll.getCreateAveragePoint()};
    const PrepStream prep={buffers[Source],buffers[Cache],pointLimit*entries,indexCount,0,previousPatches,previousPatches,
        pointLimit*solverCount,solverCount,mDt,1.f/step,getBounceThreshold(),getFrictionOffsetThreshold(),getCorrelationDistance(),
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
        if(jobs && !thresholds.record(solver.cmd,limits)) return false;
        if(!meshes.size())
        {
            const VkBufferCopy copy={forceOffset,0,forceBytes};
            vkCmdCopyBuffer(solver.cmd,buffers[Cache].handle,buffers[Impulses].handle,1,&copy);
        }
        else
        {
            // Avoid one host copy region per manager. The SDK consumes
            // mesh impulses directly in the force/face part of SphereReport.
            const PxU64 prefix=PxU64(primitives.size())*pointLimit*4;
            const PxU64 friction=PxU64(solverCount)*pointLimit*4;
            const VkBufferCopy copies[]={{forceOffset+friction,friction,forceBytes-friction},{forceOffset,0,prefix}};
            vkCmdCopyBuffer(solver.cmd,buffers[Cache].handle,buffers[Impulses].handle,prefix ? 2u : 1u,copies);
            const PxU32 groups=(meshes.size()+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
            const ImpulseParams params={meshes.size(),width*128,PxU32(previousMesh.offset/16)+52,
                PxU32((forceOffset+prefix)/4),PxU32((ContactChanges::reportBytes(primitives.size(),pointLimit)+
                meshForcesOffset(ll.getCreateAveragePoint()))/4),meshReportBytes(ll.getCreateAveragePoint())/4};
            const Buffer* src[]={&buffers[OldMesh],&buffers[Cache],&buffers[Reports]};
            meshForces.updateBindings(src,3);
            meshForces.bind(solver.cmd);
            vkCmdPushConstants(solver.cmd,meshForces.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
            vkCmdDispatch(solver.cmd,width,rows,1);
        }
    }
    if(!solver.finish()) return false;
    const PxU32* status=static_cast<PxU32*>(buffers[Status].mapped);
    if(*status) { fail("TGS device validation",*status); return false; }
    // The device assigns padded lane IDs. Keep the cache itself on device,
    // and use the returned permutation for next frame's history references.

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
            if(manager>=solverCount) return false;
            const PxU32 nprim=primitives.size();
            const PxU32 owner=manager<nprim ? primitives.slots[manager] : meshes.slots[(manager-nprim)/4];
            auto& id=next[owner].id[manager<nprim ? 0 : (manager-nprim)%4];
            if(id) return false;
            id=lane+1;
            ++routed;
        }
        if(routed!=entries) return false;
        if(jobs)
        {
            const auto& header=*static_cast<const ThresholdHeader*>(limits.packet.mapped);
            if(header.error || header.count>jobs) { fail("force threshold",header.error); return false; }
            const auto* records=reinterpret_cast<const ThresholdEvent*>(&header+1);
            auto& changes=getForceChangedThresholdStream();
            for(PxU32 j=0;j<header.count;j++)
            {
                const auto& record=records[j];
                if(record.manager>=bucket.count || record.exceeded>1 || record.node0>=record.node1 ||
                   next[record.manager].threshold!=NoEvent || !next[record.manager].id[0]) return false;
                auto* cm=bucket.managers[record.manager];
                if(!(cm->getWorkUnit().mFlags&PxcNpWorkUnitFlag::eFORCE_THRESHOLD)) return false;
                next[record.manager].threshold=record.exceeded ? Above : Below;
            }
            if(!changes.resize(header.count)) return false;
            for(PxU32 j=0;j<header.count;j++)
            {
                const auto& record=records[j];
                changes[j]={bucket.managers[record.manager]->getShapeInteraction(),record.impulse,record.limit,
                            PxNodeIndex(record.node0),PxNodeIndex(record.node1),record.total,0};
            }
        }
        PxSwap(buffers[OldCache],buffers[Cache]);
    }
    for(PxU32 i=0;i<bucket.count;++i)
    {
        auto& out=bucket.outputs[i];
        History{History::read(out).contact,next[i].id[0] ? i+1 : 0}.write(out);
    }
    historyIndex^=1;
    previousBase=previousPatches;
    previousPatches=patches;
    if(reportAccelerations)
    {
        reportNodes=nodes;
        reportCapacity=capacity;
        reportStart=start;
        reportEnd=total;
        reportsReady=true;
    }
    for(PxU32 i=start;i<total;++i) commitBody(bodyAt(sim,slots[i].node),sims[slots[i].node]);
    return true;
}
}

void readBodyAcceleration(const Dy::Context& dynamics,PxU32 node,PxU32& lastNode,PxVec3& linear,PxVec3& angular)
{
    static_cast<const SceneDynamics&>(dynamics).readAcceleration(node,lastNode,linear,angular);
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
