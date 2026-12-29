// SPDX-License-Identifier: Apache-2.0
#include "SceneDynamics.h"
#include <atomic>
#if defined(PX_VK_POSE_PROOF)
#include <cstdio>
#endif
#include "PxVulkanDevice.h"
#include "ConvexCoreShape.h"
#include "PxsVulkanContactCount.h"
#include "SceneBodies.h"
#include "SceneParticles.h"
#include "SceneVolumes.h"
#include "SceneSurfaces.h"
#include "NpScene.h"
#include "NpRigidDynamic.h"
#include "ScBodySim.h"
#include "ScArticulationSim.h"
#include "SceneArticulations.h"
#include "SceneRead.h"
#include "SceneD6Read.h"
#include "SceneContactRead.h"
#include "SceneSDF.h"
#include "SceneSDFPairs.h"
#include "SceneWrite.h"
#include "SceneShapes.h"
#include "ScenePoses.h"
#include "BroadPhase.h"
#include "PrimitiveNphase.h"
#include "ConvexHull.h"
#include "BpAABBManagerBase.h"
#include "SceneMeshQueries.h"
#include "SceneMeshes.h"
#include "PxContact.h"
#include <cstring>
#include "RigidPartition.h"
#include "SceneJoints.h"
#include "TgsBodies.h"
#include "ForceThreshold.h"
#include "ContactModify.h"
#include "DyThresholdTable.h"
#include "PxsContext.h"
#include "PxsNphaseImplementationContext.h"
#include "PxsSimpleIslandManager.h"
#include "PxsContactManager.h"
#include "PxsMaterialManager.h"
#include "PxvGeometry.h"
#include "PxvGlobals.h"
#include "PxContactModifyCallback.h"
#include "DyContext.h"
#include "CmTask.h"
#include "CmFlushPool.h"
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
    case PxGeometryType::eCONVEXCORE:
    {
        const auto& c=static_cast<const PxConvexCoreGeometry&>(g);
        PxVec3 size;
        if(!coreDimensions(c,size)) return false;
        s.x=size.x; s.y=size.y; s.z=size.z;
        s.reserved[0]=PxU32(c.getCoreType());
        const float margin=c.getMargin();
        PxMemCopy(&s.reserved[1],&margin,sizeof(margin));
        break;
    }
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
PxsRigidBody& bodyAt(const IG::IslandSim&,PxU32 node);

class SceneDynamics final : public Dy::Context,public PxsBatchNphase
{
    PxsContext& ll;
    // Null only for an explicitly selected SDK broad phase. Solver and
    // narrow phase always use the retained Vulkan device in either case.
    Bp::BroadPhase* bp;
    SceneShapeCache localShapes;
    mutable std::atomic<bool> localError{false};
    const Bp::BoundsArray& bounds;
    PrimitiveNphase np;
    ComputePass postSolve;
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
    } primitives,meshes,sdfPairs;
    PxArray<PxU32> sdfIndices,coreMeshSlots;
    // Stable work-unit indices and transient solver patch slots are separate.
    static constexpr PxU32 meshTag=0x80000000u;
    // Zero means no event. The other states also detect duplicate GPU outputs.
    enum ThresholdState : PxU32 { NoEvent, Below, Above };
    struct Lanes { PxU32 first,count; ThresholdState threshold; };
    PxArray<PxU32> laneIds[2];
    PxArray<PxU32> refresh;
    ContactModify modify;
    ForceThreshold thresholds;
    bool thresholdsReady=false;
    PxArray<ThresholdJob> thresholdJobs;
    PxArray<PxU32> firstSolver;
    PxArray<Lanes> history[2];
    PxU32 historyIndex=0;
    PxU32 regularSlots() const { return primitives.size()+4*meshes.size(); }
    PxU32 solverSlots() const { return regularSlots()+sdfContacts.patches(); }
    PxU32 forceSlots() const { return regularSlots()*pointLimit+sdfContacts.points(); }
    bool meshReady=false;
    MeshHistory previousMesh;
    PxU32 meshCapacity=0;
    SceneMeshQueries meshQueries;
    struct ImpulseParams { PxU32 pairs,rowSize,firstState,firstForce,firstReport,reportWords; };
    ComputePass meshForces;
    TgsBodies solver;
    SceneBodies sceneBodies;
    SceneArticulations articulations;
    SceneRead reader;
    SceneShapes sceneShapes;
    SceneReadQueue<SceneWrite> writer;
    ScenePoses scenePoses;
    // A retained simple-primitive input is immutable until the next upload.
    // Pool addresses alone never establish registration identity.
    struct PrimitiveOrder
    {
        struct Key
        {
            PxU32 first,second,range0,range1;
            bool matches(const Key& k) const
            {
                return first==k.first && second==k.second && range0==k.range0 && range1==k.range1;
            }
        };
        PxArray<Key> keys;
        PxArray<PxU8> used;
        PxU32 pairs=0,host=0,shapes=0,points=0,pcm=0;
        PxU32 flags=0,edges=0,endpoints=0;
        bool compactOwners=false;
        std::atomic<bool> dirty{true};
        static Key key(const PxcNpWorkUnit& u,const ScenePoses& poses)
        {
            // collect() bounds IDs to 30 bits. Only types 0..3 are eligible.
            return {(u.mTransformCache0<<2)|PxU32(u.getGeomType0()),
                    (u.mTransformCache1<<2)|PxU32(u.getGeomType1()),
                    poses.rangeIndex(u.mTransformCache0),poses.rangeIndex(u.mTransformCache1)};
        }
    } primitiveOrder;
    // A replay stores only single-patch, one-to-one routes. Topology
    // belongs to RigidPartition. Without a complete registration proof,
    // compare all mutable work-unit inputs, including on no-touch frames.
    struct RouteKey
    {
        PxU32 edge,np,flags,uid;
        float rest,radius,minRadius;
        static RouteKey make(const PxcNpWorkUnit& u,PxU32 uid)
        {
            return {u.mEdgeIndex,u.mNpIndex,u.mFlags,uid,u.mRestDistance,
                    u.mTorsionalPatchRadius,u.mMinTorsionalPatchRadius};
        }
    };
    static_assert(sizeof(RouteKey)==28,"No padding in route keys");
    PxArray<RouteKey> routeKeys;
    PxU64 publishedRouteOffset=0;
    // A single successful seed, followed by exactly one dense NP pass.
    // Do not infer identity from a manager pointer, reused handle or count.
    enum class RouteProof { Empty,Seed,Dense };
    RouteProof routeProof=RouteProof::Empty;
    RigidPartition partition;
    SceneJoints joints,linkJoints;
    SceneD6Read d6Reader;
    SceneContactRead contactReader;
    SceneSDF sdf;
    SceneSDFPairs sdfContacts;
    TgsPartitionPlan plan;
    RigidPartition::LinkPlan linked;
    PxArray<RigidPartition::LinkRange> treeRanges;
    PxArray<PxU32> linkOrder;
    PxArray<TgsBodySlot> prescribed;
    PxArray<VkBufferCopy> editedLinks,thresholdLinks;
    ContactEvents events;
    PartitionBucket bucket={};
    PxU32 pointLimit=2,previousPcmPairs=0;
    const PxU32 maxPartitions,staticWidth;
    const bool substeps,pgs,frictionEveryIteration;
    const bool allowDeviceContacts;
    bool deviceContacts=false;
    PxU32 deviceForceWord=PX_MAX_U32;
    const bool reportAccelerations;
    // Ordinary CPU mirrors, with no post-solver CCD corrections, sleep
    // rollback or frozen-body transitions. These scene flags are immutable.
    const bool stableMirror;
    bool reportsReady=false;
    bool ready=false,surfaceOnly=false,volumeOnly=false,volumeCompleted=false;
    enum Index { Input,NpDeviceInput,NpDeviceStatus,DeviceChanges,DeviceReports,PoseUpload,Poses,Contacts,
                 Changes,Reports,NpStatus,Source,SourceUpload,Velocities,Refs,
                 Active,Bodies,Status,StatusReadback,Rows,Cache,OldCache,Impulses,ThresholdWork,ThresholdPacket,
                 MeshMaterials,MeshScratch,MeshReadback,MeshOutput,OldMesh,MeshChanges,
                 JointInput,LinkJointInput,LinkInput,LinkRefs,ThresholdSlots,ThresholdSource,ParticleLeaves,ParticleStatus,Count };
    Buffer buffers[Count];
    VkDeviceSize impulseBytes(PxU32 extraPoints,PxU32 extraPatches) const
    {
        static_assert(sizeof(PxFrictionPatch)==13*4,"GPU friction report");
        return ((PxU64(forceSlots())+extraPoints+(PxU64(solverSlots())+extraPatches)*13+3)/4)*16;
    }
    PxU32 previousPairs=0,previousPatches=0,previousBase=0;
    bool reserve(Index id,VkDeviceSize bytes,bool host=false,VkDeviceSize preserve=0)
    {
        Buffer& b=buffers[id];
        if(b.handle && b.size>=bytes) return true;
        Buffer tmp;
        VkDeviceSize capacity=PxMax<VkDeviceSize>(bytes,256);
        if(capacity<np.ctx.properties.limits.maxStorageBufferRange/2)
            capacity+=capacity/2;
        // Device-owned scenes can grow several small solver buffers on the
        // same first contact. Give the affected buffers a small floor on
        // demand. Two alternating histories plus all other floors total
        // 196 KiB. Keep the existing growth policy above those capacities.
        if(sceneBodies.deviceMotion())
        {
            VkDeviceSize minimum=0;
            switch(id)
            {
                case Cache: case OldCache: minimum=49152; break;
                case Rows: minimum=32768; break;
                case Velocities: minimum=16384; break;
                case JointInput: case Source: minimum=8192; break;
                case Changes: case DeviceChanges: case Reports: case DeviceReports:
                case Contacts: case Impulses:
                case SourceUpload: case Status: case StatusReadback: minimum=4096; break;
                default: break;
            }
            capacity=PxMax(capacity,minimum);
        }
        // Host consumption of contact reports, partition inputs and writeback
        // is field-by-field. Avoid repeated uncached loads on discrete GPUs.
        const bool readback=id==Input || id==SourceUpload || id==Changes || id==Reports ||
                            id==NpStatus || id==StatusReadback || id==Impulses ||
                            id==MeshChanges || id==MeshReadback || id==ThresholdPacket || id==ParticleLeaves;
        if(!tmp.create(np.ctx,capacity,host,id==MeshScratch,readback))
        {
            tmp.destroy(np.device);
            return false;
        }
        if(preserve) PxMemCopy(tmp.mapped,b.mapped,size_t(preserve));
        b.destroy(np.device);
        b=tmp;
        return true;
    }
    void markFailed() const
    {
        if(bp) failScene(*bp);
        else localError=true;
    }
    void fail(const char* phase,PxU32 status=0)
    {
        if(failed()) return;
        markFailed();
        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR,PX_FL,
            "Vulkan scene failed at %s (status %u). Refusing CPU substitution.",phase,status);
    }
    bool recoverVolumeOverflow()
    {
        if(!volumes.contactOverflow()) return false;
        particles.cancel();
        femOverflow=true;
        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR,PX_FL,
            "Vulkan particle-volume contact capacity exceeded. Increase maxDeformableVolumeContacts or reduce overlap.");
        return true;
    }
    bool collide(PxU32 existingSize);
    bool collideMeshes(PxU32 materials);
    bool collideSdf(PxU32 materials);
    bool bindMeshes();
    static PxU32 seed(const PxsContactManager& cm,const PxsContactManagerOutput& out)
    {
        const PxI32 touch=(out.statusFlag&PxsContactManagerStatusFlag::eHAS_TOUCH) ? 1 :
                          (out.statusFlag&PxsContactManagerStatusFlag::eHAS_NO_TOUCH) ? -1 : 0;
        return ContactEvents::initialState(cm,touch,out.nbPatches);
    }
    bool solve();
    struct BodySample
    {
        PxU32 node,shape,iterations;
        float reportThreshold;
    };
    PxArray<BodySample> bodySamples;
    PxU32 boundPosition=0,boundVelocity=0;
    // Samples cache shape/iteration metadata, never lagged ordinary motion.
    // Ordinary reuse requires the committed SDK state to match mirror and
    // device after transient flags have been consumed by ScAfterIntegration.
    // All three copies are published every frame. Any edit forces resampling.
    std::atomic<bool> bodySamplesValid{false};
    PxU32 bodyBlock=0;
    bool commitPending=false;
    bool compactMotion=false;
    bool singleShapeRows=false;
    void sampleRange(PxU32 first,PxU32 end);
    void commitRange(PxU32 first,PxU32 end);
    void launchRanges(PxBaseTask* continuation,bool commit);
    void solveSampled(PxBaseTask* continuation);
    void finishSampled(PxBaseTask*);

public:
    SceneDynamics(PxsContext& low,IG::SimpleIslandManager& islands,Cm::VirtualAllocatorCallback& allocator,
                  Bp::BroadPhase* broad,PxVulkanContext* solverDevice,const Bp::BoundsArray& shapeBounds,const PxSceneDesc& desc,PxU64 id)
        : Dy::Context(islands,allocator,allocator,low.getSimStats(),desc.maxBiasCoefficient,
                      desc.getTolerancesScale().length,id,desc.flags),
          ll(low),bp(broad),bounds(shapeBounds),np(bp?sceneDevice(*bp):static_cast<vk::Context&>(*solverDevice)),postSolve(np.ctx),modify(np.ctx),thresholds(np.ctx),
          mesh(np.ctx),geometryCache(np.ctx),meshQueries(np.ctx),meshForces(np.ctx),solver(np.ctx),
          sceneBodies(np.ctx,desc.flags&PxSceneFlag::eENABLE_DIRECT_GPU_API?SceneBodies::Motion::Device:SceneBodies::Motion::Mirror),
          articulations(np.ctx,desc.flags&PxSceneFlag::eENABLE_DIRECT_GPU_API?SceneArticulations::Motion::Device:SceneArticulations::Motion::Mirror),reader(np.ctx),
          sceneShapes(np.ctx,bp?shapeCache(*bp):localShapes),writer(np.ctx),scenePoses(np.ctx),partition(islands,true),d6Reader(np.ctx),
          contactReader(np.ctx),sdf(np.ctx),sdfContacts(np.ctx),
          maxPartitions(desc.gpuMaxNumPartitions),staticWidth(desc.gpuMaxNumStaticPartitions),
          substeps(desc.flags & PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS),
          pgs(desc.solverType==PxSolverType::ePGS),
          frictionEveryIteration(desc.flags & PxSceneFlag::eENABLE_FRICTION_EVERY_ITERATION),
          allowDeviceContacts(!desc.filterCallback && !(desc.flags&PxSceneFlag::eENABLE_CCD)),
          reportAccelerations(desc.flags & PxSceneFlag::eENABLE_BODY_ACCELERATIONS),
          stableMirror((desc.flags&PxSceneFlag::eDISABLE_SLEEPING) &&
              !(desc.flags&(PxSceneFlag::eENABLE_DIRECT_GPU_API|PxSceneFlag::eENABLE_CCD|PxSceneFlag::eENABLE_STABILIZATION))),
          particles(np.ctx,geometryCache,sdf,desc.gpuDynamicsConfig.maxParticleContacts),surfaces(sdf)
    {
        mMaxSolverConstraintSize=0;
        mSimulationController=NULL;
    }
    ~SceneDynamics() override
    {
        writer.visit([](SceneWrite& pass){ pass.abandon(); });
        articulations.writer.visit([](SceneArticulationWrite& pass){ pass.abandon(); });
        reader.retireAll();
        writer.retireAll();
        d6Reader.retireAll();
        contactReader.retireAll();
        if(!bp) localShapes.destroy(np.device);
        for(PxU32 i=0;i<Count;++i) buffers[i].destroy(np.device);
    }
    bool failed() const { return bp?hasBroadPhaseError(*bp):localError.load(); }
    bool prepareRigidAccelerations(PxsExternalAccelerationProvider& rows,PxU32 count)
    {
        if(failed()) return false;
        if(&rows==&mRigidExternalAccelerations && count)
        {
            PxMutex::ScopedLock lock(rows.mLock);
            // Every task uses the same island extent. After publication other
            // tasks may already be writing their own nodes. Never resize then.
            if(rows.mArraySize==count) return true;
            if(!rows.mArraySize && rows.mAccelerations.resize(count))
            {
                rows.mArraySize=count;
                return true;
            }
        }
        fail("rigid acceleration storage",count);
        return false;
    }
    void destroy() override { PX_DELETE_THIS; }
    void setSimulationController(PxsSimulationController* c) override { mSimulationController=c; }
    PxSolverType::Enum getSolverType() const override { return pgs ? PxSolverType::ePGS : PxSolverType::eTGS; }
    void mergeResults() override {}
    bool read(const NpScene& scene,PxVulkanContext& context,const PxVulkanRigidRead& request,SceneReadBatch* batch=nullptr)
    {
        if(&context!=&np.ctx || failed()) return false;
        sceneBodies.restoreMotion();
        return reader.submit(scene,sceneBodies,request,reportsReady,mIslandManager.getAccurateIslandSim().getNbNodes(),batch);
    }
    // PxvSimStats is reset at beginUpdate. The public demand counters
    // instead describe the entire lifetime of this scene.
    PxU32 peakPoints=0,peakPatches=0;
    SceneParticles particles;
    SceneVolumes volumes;
    SceneSurfaces surfaces;
    bool femOverflow=false,surfaceCompleted=false;
    struct KinematicInput { Sc::BodyCore* body; PxVec3 linear,angular; };
    PxArray<KinematicInput> kinematicInputs;
    struct PendingLoad
    {
        Sc::BodySim* body;
        PxVec3 linearPerSec,angularPerSec,linearPerStep,angularPerStep;
        PxVec3 linear,angular;
        bool acceleration,impulse,direct;
    };
    PxArray<PendingLoad> pendingLoads;
    void saveLoad(Sc::BodySim& body)
    {
        const bool acceleration=body.readVelocityModFlag(Sc::VMF_ACC_DIRTY);
        const bool impulse=body.readVelocityModFlag(Sc::VMF_VEL_DIRTY);
        if(!acceleration && !impulse) return;
        const auto* state=body.getSimStateData(false);
        if(!state) return;
        const auto& core=body.getBodyCore();
        const auto& v=*state->getVelocityModData();
        if(!pendingLoads.pushBack({&body,v.linearPerSec,v.angularPerSec,v.linearPerStep,v.angularPerStep,core.getLinearVelocity(),
            core.getAngularVelocity(),acceleration,impulse,body.readInternalFlag(Sc::ActorSim::BF_VULKAN_ACCELERATION)!=0}))
            fail("FEM load snapshot");
    }
    void saveFemKinematics(Sc::BodyCore* const* bodies,PxU32 count)
    {
        if(!surfaces.active() && !volumes.hasFrame()) return;
        // Split simulation calls kinematicsSetup at both collide and
        // advance. Keep the first sample of each actor. The active list
        // may grow when targets are set after fetchCollision.
        const PxU32 prior=kinematicInputs.size();
        PxU32 first=0;
        while(first<count && first<prior && kinematicInputs[first].body==bodies[first]) ++first;
        if(!kinematicInputs.resizeUninitialized(prior+(count-first))) { fail("FEM kinematic snapshot"); return; }
        for(PxU32 i=first;i<count;i++)
        {
            auto* body=bodies[i];
            kinematicInputs[prior+(i-first)]={body,body->getLinearVelocity(),body->getAngularVelocity()};
        }
    }
    bool predictParticles(float dt,const PxVec3& gravity)
    {
        if(!particles.needsPrediction) return !surfaces.hasSweep();
        if(!ready) ready=np.init() && solver.init() && sceneBodies.init();
        if(!ready || !reserve(ParticleLeaves,64ull*particles.systems.size(),true) || !reserve(ParticleStatus,4,true) ||
           !particles.predict(solver,buffers[ParticleLeaves],buffers[ParticleStatus],gravity,dt,!pgs,substeps,
                              surfaces.hasSweep()?&surfaces:nullptr))
        {
            particles.cancel();
            PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Vulkan particle prediction failed before broad phase.");
            return false;
        }
        return true;
    }
    vk::Context& deviceContext() { return np.ctx; }
    void trackShape(const PxsShapeCore& shape,bool added) override
    {
        if(!sdf.track(shape,added)) fail("shape identity table");
    }
    PxU32 indexOf(const PxsShapeCore& shape) const { return sdf.indexOf(shape); }
    bool querySDF(PxVulkanContext& context,const PxVulkanSDFQuery& request)
    {
        return &context==&np.ctx && !failed() && sdf.submit(request);
    }
    void trackTree(Sc::ArticulationSim& tree,bool added)
    {
        if(!articulations.reader.track(tree,added)) fail("articulation identity table");
    }
    const PxArticulationGPUAPIMaxCounts& treeLimits() const { return articulations.reader.counts(); }
    bool updateTrees(NpScene& scene,PxVulkanContext* context,const PxVulkanArticulationCompute* request,
                     bool asynchronous,bool propagate=false)
    {
        if((request && context!=&np.ctx) || failed()) return false;
        // A queued rigid pose publishes only at a safe point, before
        // the broad phase can consume its shape transforms and bounds.
        if(!request && !writer.wait()) return false;
        if(asynchronous && request && (propagate || request->type==PxArticulationGPUAPIComputeType::eUPDATE_KINEMATIC))
        {
            auto* slot=articulations.writer.acquire();
            return slot && slot->propagate(scene,articulations.reader,sceneShapes,*request);
        }
        // Simulation and synchronous computations consume the exact dirty
        // selection. An asynchronous read may never wait for its producer.
        if(articulations.reader.hasPendingMotion() && !articulations.writer.wait(!asynchronous)) return false;
        if(asynchronous) return request && articulations.update.enqueue(scene,articulations.reader,sceneShapes,*request);
        return articulations.update.submit(scene,articulations.reader,sceneShapes,request) &&
               (request || !sceneBodies.deviceMotion() ||
                sceneShapes.refresh(scene.getScScene(),sceneBodies,articulations.reader));
    }
    bool setTrees(PxVulkanContext& context,const PxVulkanArticulationWrite& request,PxReal wake,bool asynchronous)
    {
        if(&context!=&np.ctx || failed()) return false;
        if(!asynchronous && articulations.reader.hasPendingMotion() && !articulations.writer.wait()) return false;
        auto* slot=articulations.writer.acquire();
        return slot && slot->submit(articulations.reader,request,wake,asynchronous);
    }
    bool getTrees(PxVulkanContext& context,const PxVulkanArticulationRead& request)
    {
        return &context==&np.ctx && !failed() && articulations.reader.submit(articulations,request);
    }
    void setD6(PxU32 id,bool live)
    {
        if(!d6Reader.setOwner(id,live)) fail("D6 identity table",id);
    }
    bool getContacts(PxVulkanContext& context,const PxVulkanContactRead& request,SceneReadBatch* batch=nullptr)
    {
        // A frame without a solve still has contacts but zero impulses.
        // The buffers are pinned until nextFrame() retires every read.
        const bool resident=deviceForceWord!=PX_MAX_U32 && !femOverflow;
        return &context==&np.ctx && !failed() &&
               contactReader.submit(request,buffers[deviceContacts?DeviceReports:Reports],
                                    buffers[resident?OldCache:Impulses],modify.reports(),resident?deviceForceWord:0,batch);
    }
    bool getD6(PxVulkanContext& context,const PxVulkanD6Read& request)
    {
        return &context==&np.ctx && !failed() &&
               d6Reader.submit(request,buffers[JointInput],buffers[Status],buffers[LinkJointInput],buffers[LinkInput]);
    }
    bool readContactBatch(PxVulkanContext& context,const PxVulkanContactRead& contacts,SceneReadBatch& batch)
    {
        if(!batch.joints) return getContacts(context,contacts,&batch);
        SceneD6Read::Deferred deferred;
        if(!d6Reader.submit(*batch.joints,buffers[JointInput],buffers[Status],buffers[LinkJointInput],buffers[LinkInput],
                            &deferred)) return false;
        batch.commands[2]=deferred.command;
        if(!getContacts(context,contacts,&batch)) return false;
        d6Reader.commit(deferred);
        return true;
    }
    bool write(NpScene& scene,PxVulkanContext& context,const PxVulkanRigidWrite& request,bool asynchronous)
    {
        if(&context!=&np.ctx || failed() || (!asynchronous && (!reader.wait() || !writer.wait()))) return false;
        // Even queued writes may replace velocity without touching CPU poses.
        // External forces and torques affect the next solve, not this CCD input.
        if(request.offsets[PxRigidDynamicGPUAPIWriteType::eGLOBAL_POSE]!=VK_WHOLE_SIZE ||
           request.offsets[PxRigidDynamicGPUAPIWriteType::eLINEAR_VELOCITY]!=VK_WHOLE_SIZE ||
           request.offsets[PxRigidDynamicGPUAPIWriteType::eANGULAR_VELOCITY]!=VK_WHOLE_SIZE)
            sceneShapes.discardDistances();
        sceneBodies.restoreMotion();
        // Even a force-only write can mutate a shared row independently
        // of the SDK's ordinary property setters. Wait before resampling.
        if(stableMirror) invalidateBodySamples();
        auto* slot=writer.acquire();
        return slot && slot->submit(scene,sceneBodies,sceneShapes,request,
                                    mIslandManager.getAccurateIslandSim().getNbNodes(),asynchronous);
    }
    void registerBody(PxU32 node)
    {
        sceneShapes.discardDistances();
        invalidateBodySamples();
        if(!sceneBodies.registerBody(node)) fail("Direct insertion");
    }
    void invalidateBodySamples() { bodySamplesValid.store(false,std::memory_order_relaxed); }
    void queueDirectTarget(PxU32 node) { sceneShapes.discardDistances(); sceneBodies.queueTarget(node); }
    void retire(PxU32 node)
    {
        sceneShapes.discardDistances();
        invalidateBodySamples();
        sceneBodies.discardMass(node);
        sceneBodies.forgetTransition(node);
        if(sceneBodies.readKinematic(node)) sceneBodies.eraseKinematic(node,3);
        sceneBodies.retire(node);
    }
    void preserveDirectMass(const Sc::BodySim& body)
    {
        const auto& c=body.getBodyCore().getCore();
        if(body.isArticulationLink())
        {
            if(auto* tree=body.getArticulation()) articulations.reader.rememberMass(*tree,c);
            return;
        }
        sceneBodies.rememberMass(body.getNodeIndex().index(),c.inverseMass,c.inverseInertia);
    }
    void preserveDirectMassFrame(const Sc::BodySim& body,PxQuat& actor)
    {
        sceneShapes.discardDistances();
        if(body.isArticulationLink())
        {
            if(auto* tree=body.getArticulation()) articulations.reader.rememberFrame(*tree,body.getBodyCore().getCore());
            return;
        }
        sceneBodies.rememberFrame(body.getNodeIndex().index(),body.getBody2Actor().q,body.getBody2World().q,actor);
    }
    void preserveDirectJointFrame(const Sc::BodySim& body,const Dy::ArticulationJointCore& joint)
    {
        if(auto* tree=body.getArticulation())
            articulations.reader.rememberJoint(*tree,body.getBodyCore().getCore(),joint);
    }
    void setDirectActorRotation(PxU32 node,const PxQuat& actor)
    {
        if(const auto* f=sceneBodies.priorFrame(node))
            sceneBodies.publishFrame(node,actor,actor*f->local);
    }
    void invalidateDirectVelocity(Sc::BodySim& body,PxU32 mask,bool reset)
    {
        sceneShapes.discardDistances();
        const PxU32 node=body.getNodeIndex().index();
        const auto* v=sceneBodies.readKinematic(node);
        // On dynamic -> kinematic the body is explicitly put to sleep.
        // The first acceleration sample measures the change to zero
        // from the previous Direct sample, even if the body never woke.
        if(reset && body.isKinematic())
        {
            sceneBodies.resetVelocity(node);
            auto& actor=*static_cast<NpRigidDynamic*>(body.getPxActor());
            auto* scene=actor.getNpScene();
            const PxU32 index=actor.getRigidActorArrayIndex();
            if(scene && (scene->getFlagsFast()&PxSceneFlag::eENABLE_BODY_ACCELERATIONS) &&
               index<scene->getRigidDynamicsAccelerations().size())
            {
                const auto& core=body.getBodyCore();
                auto& table=sceneBodies.pendingTransitions();
                if(!table.reserve(2*(table.size()+1))) fail("kinematic acceleration history");
                else table[node]={v && (v->mask&1)?v->linear:core.getLinearVelocity(),
                                  v && (v->mask&2)?v->angular:core.getAngularVelocity()};
            }
        }
        if(v) sceneBodies.eraseKinematic(node,mask);
    }
    void invalidatePrimitiveOrder() { primitiveOrder.dirty.store(true,std::memory_order_relaxed); }
    void invalidate(PxU32 id)
    {
        invalidatePrimitiveOrder();
        invalidateBodySamples();
        sceneShapes.invalidate(id);
        writer.visit([id](SceneWrite& pass){ pass.invalidate(id); });
        articulations.writer.visit([id](SceneArticulationWrite& pass){ pass.invalidate(id); });
    }
    bool editedShape(const Sc::BodySim& body)
    {
        return sceneBodies.deviceMotion() && sceneShapes.editedShape(body,sceneBodies,articulations.reader);
    }
    void distances(Sc::Scene& scene,const PxBitMap& rigid,const PxBitMap& links,float dt)
    {
        if(!sceneShapes.contactDistances(scene,sceneBodies,articulations.reader,mIslandManager.getAccurateIslandSim(),
                                         rigid,links,dt))
            fail("speculative CCD contact distances");
    }
    DirectShapeRows directRows(PxU32 count) const
    {
        const auto& cache=sceneShapes.output();
        if(!singleShapeRows || !bodySamplesValid.load(std::memory_order_relaxed) ||
           !count || count!=bodySamples.size() || count!=cache.active.size() ||
           !cache.published || femOverflow || failed()) return {};
        // Ordinary SDK publication runs after lost-contact processing.
        // A count alone does not establish that the same nodes survived.
        if(!sceneBodies.deviceMotion())
        {
            const auto& sim=mIslandManager.getAccurateIslandSim();
            if(!stableMirror || sim.getNbActiveNodes(IG::Node::eRIGID_BODY_TYPE)!=count) return {};
            const auto* active=sim.getActiveNodes(IG::Node::eRIGID_BODY_TYPE);
            for(PxU32 i=0;i<count;++i)
                if(active[i].index()!=bodySamples[i].node || bodySamples[i].shape!=cache.active[i]) return {};
        }
        return {cache.active.begin(),&cache.result(0)};
    }
    const RigidShapeResult* integrated(PxU32 id) const
    {
        if(femOverflow || failed()) return nullptr;
        const auto& cache=sceneShapes.output();
        const PxU32 index=cache.find(id);
        if(index!=PX_MAX_U32) return &cache.result(index);
        markFailed();
        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR,PX_FL,
            "Vulkan integration produced no shape result for element %u",id);
        return nullptr;
    }
    void readAcceleration(PxU32 node,PxU32& lastNode,PxVec3& linear,PxVec3& angular) const
    {
        // A frame with no dynamic solve keeps the last published values.
        if(!reportsReady) { lastNode=PX_MAX_U32; return; }
        if(const auto* value=sceneBodies.acceleration(node,lastNode))
        {
            linear=unpack(value[0]);
            angular=unpack(value[1]);
        }
        else linear=angular=PxVec3(0);
    }
    void runNphase(PxsContactManagers& managers,PxU32 existingSize) override
    {
        if(failed()) return;
        surfaceOnly=!ready && surfaces.active() && !surfaces.hasDynamics() && !managers.mContactManagerMapping.size();
        if(surfaceOnly) return;
        // Kinematics with rigid contacts need regular narrow phase. Reused
        // rigid scenes still have to drain their normal contact state.
        volumeOnly=!ready && volumes.hasFrame() && !volumes.hasDynamics() && !particles.systems.size() && !managers.mContactManagerMapping.size();
        if(volumeOnly) return;
        if(!ready)
        {
            ready=np.init() && solver.init() && sceneBodies.init();
            if(!ready) { fail("pipeline creation"); return; }
        }
        bucket={managers.mContactManagerMapping.begin(),managers.mOutputContactManagers.begin(),
                managers.mContactManagerMapping.size()};
        if(!collide(existingSize)) fail("discrete narrow phase");
    }
    PxVulkanPostSolveCallback* surfaceCallback=nullptr;
    PxVulkanPostSolveCallback* volumeCallback=nullptr;
    bool notifyPostSolve(bool surface,bool volume)
    {
        // Both solvers have committed and validated the actor buffers. A
        // single optional submission covers both types in a mixed scene.
        if(!surface && !volume) return true;
        if((!postSolve.pool && !postSolve.createCommands()) || !postSolve.begin()) return false;
        const auto cmd=postSolve.cmd;
        auto synchronize=[cmd]()
        {
            VkMemoryBarrier barrier={};
            barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
            barrier.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        };
        synchronize();
        if(surface) { surfaceCallback->onPostSolve(cmd); synchronize(); }
        if(volume) { volumeCallback->onPostSolve(cmd); synchronize(); }
        return postSolve.finish();
    }
    bool schedule(PxLightCpuTask& postPartitioning,PxBaseTask& postSolver,float dt,const PxVec3& gravity);
    void update(Cm::FlushPool&,PxBaseTask*,PxBaseTask*,PxBaseTask*,PxvNphaseImplementationContext*,
                PxU32,PxU32,PxReal dt,const PxVec3& gravity,Cm::PinnableBitMap&) override
    {
        const bool notifySurface=surfaceCallback && surfaces.active();
        const bool notifyVolume=volumeCallback && volumes.hasFrame();
        updateScene(dt,gravity);
        finishUpdate(gravity,notifySurface,notifyVolume);
    }
    void finishUpdate(const PxVec3& gravity,bool notifySurface,bool notifyVolume)
    {
        if(femOverflow && !failed())
        {
            contactReader.discardImpulses(buffers[Reports],buffers[Impulses],modify.reports());
            // In reverse so a reordered split list restores the first
            // sample even for actors present in both setup passes.
            for(PxU32 i=kinematicInputs.size();i>0;--i)
            {
                const auto& saved=kinematicInputs[i-1];
                saved.body->setLinearVelocity(saved.linear,true);
                saved.body->setAngularVelocity(saved.angular,true);
            }
        }
        kinematicInputs.clear();
        // A recoverable FEM overflow has no published state. The retry
        // must still see the previous device mass and inertia.
        if(!femOverflow && !failed())
        {
            const auto& sim=mIslandManager.getAccurateIslandSim();
            auto& transitions=sceneBodies.pendingTransitions();
            for(auto it=transitions.getIterator();!it.done();++it)
            {
                const PxU32 node=it->first;
                const auto& c=bodyAt(sim,node).getCore();
                auto& value=it->second;
                if(sceneBodies.deviceMotion() && sceneBodies.hasBody(node))
                {
                    value.linear=c.linearVelocity;
                    value.angular=c.angularVelocity;
                    value.inverseDt=mInvDt;
                    continue;
                }
                value.linear=(c.linearVelocity-value.linear)*mInvDt;
                value.angular=(c.angularVelocity-value.angular)*mInvDt;
            }
            sceneBodies.publishTransitions();
            sceneBodies.flushTargets(sim.getActiveKinematics(),sim.getNbActiveKinematics());
            sceneBodies.flushMass(sim.getNbNodes());
            articulations.reader.publishProperties(gravity);
            if(!notifyPostSolve(notifySurface,notifyVolume)) fail("deformable post-solve commands");
        }
    }
    void updateScene(PxReal dt,const PxVec3& gravity)
    {
        getForceChangedThresholdStream().clear();
        reportsReady=false;
        singleShapeRows=false;
        if(failed()) { particles.cancel(); return; }
        volumeCompleted=false;
        surfaceCompleted=femOverflow=false;
        mDt=dt;
        mInvDt=1.f/dt;
        mGravity=gravity;
        if(surfaces.active())
        {
            PxU32 error=0;
            if(!surfaceOnly && (!ready || !solve())) { particles.cancel(); fail("surface rigid island"); return; }
            surfaceOnly=false;
            if(surfaceCompleted) return;
            if(femOverflow) particles.cancel();
            if(!femOverflow && volumes.hasFrame() && !volumes.collect(mIslandManager,ll,sdf)) { fail("volume contact collection"); return; }
            if(femOverflow || !surfaces.run(error,volumes.hasFrame()?&volumes:nullptr))
            {
                // Only a completed dispatch with no published state can be retried.
                if(femOverflow || error==SceneSurfaces::ContactOverflow)
                {
                    femOverflow=true;
                    PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR,PX_FL,
                        "Vulkan surface contact capacity exceeded. Increase maxDeformableSurfaceContacts or reduce overlap.");
                }
                else fail("deformable surface solve",error);
            }
            return;
        }
        if(volumeOnly)
        {
            const auto& sim=mIslandManager.getAccurateIslandSim();
            volumeOnly=false;
            if(!volumes.hasFrame() || particles.systems.size())
            { fail("unexpected mixed volume scene"); return; }
            for(PxU32 t=0;t<IG::Node::eTYPE_COUNT;++t)
                if(t!=IG::Node::eDEFORMABLE_VOLUME_TYPE && !(surfaces.registered() && t==IG::Node::eDEFORMABLE_SURFACE_TYPE) && sim.getNbActiveNodes(IG::Node::NodeType(t)))
                { fail("unexpected mixed volume node",t); return; }
            for(PxU32 t=0;t<IG::Edge::eEDGE_TYPE_COUNT;++t)
                if(t!=IG::Edge::eSOFT_BODY_CONTACT && !(surfaces.registered() && t==IG::Edge::eFEM_CLOTH_CONTACT) && sim.getNbActiveEdges(IG::Edge::EdgeType(t))) { fail("unexpected volume constraint",t); return; }
        }
        else if(!ready || !solve()) { particles.cancel(); fail("rigid island"); return; }
        if(femOverflow) return;
        PxU32 volumeError=0;
        if(!volumeCompleted && ((volumes.hasFrame() && !volumes.collect(mIslandManager,ll,sdf)) || !volumes.run(volumeError))) { particles.cancel(); fail("deformable volume solve",volumeError); return; }
        if(!particles.mixed && particles.systems.size() && (!particles.contacts || particles.predicted))
        {
            PxU32 error=0;
            if(!reserve(ParticleLeaves,64ull*particles.systems.size(),true) || !reserve(ParticleStatus,4,true) ||
               !particles.run(solver,mIslandManager.getAccurateIslandSim(),buffers[ParticleLeaves],buffers[ParticleStatus],gravity,dt,!pgs,substeps,error))
            { particles.cancel(); fail("particle solve",error); }
        }
    }
};

bool SceneDynamics::collideSdf(PxU32 materials)
{
    if(!sdfContacts.begin(sdfPairs.size(),coreMeshSlots.size())) return false;
    if(!sdfPairs.size()) return true;
    if(!reserve(MeshMaterials,PxU64(materials)*sizeof(PrimitiveMaterial),true)) return false;
    auto* table=static_cast<PrimitiveMaterial*>(buffers[MeshMaterials].mapped);
    for(PxU32 i=0;i<sdfPairs.size();++i)
    {
        const auto& cm=*sdfPairs.managers[i];
        const auto& u=cm.getWorkUnit();
        const auto& a=*u.getShapeCore0();
        const auto& b=*u.getShapeCore1();
        const PxsShapeCore* shapes[]={&a,&b};
        for(auto* shape:shapes)
        {
            if(shape->mMaterialIndex>=materials) return false;
            const auto& m=*ll.getMaterialManager()->getMaterial(shape->mMaterialIndex);
            table[shape->mMaterialIndex]={m.dynamicFriction,m.staticFriction,m.restitution,m.damping,
                PxU32(m.flags),m.fricCombineMode,m.restCombineMode,m.dampingCombineMode};
        }
        const PxU32 slot=sdfPairs.slots[i];
        if(u.mTransformCache0>=bounds.size() || u.mTransformCache1>=bounds.size()) return false;
        if(i>=sdfPairs.size()-coreMeshSlots.size())
        {
            const bool flip=isSurface(u.getGeomType0());
            auto endpoint=[&](const PxsShapeCore& shape,PxU32 id) -> CoreMesh::Instance {
                return {ll.getTransformCache().getTransformCache(id).transform,ll.getContactDistances()[id],
                        id,shape.mMaterialIndex};
            };
            auto x=endpoint(a,u.mTransformCache0),y=endpoint(b,u.mTransformCache1);
            const auto& c=static_cast<const PxConvexCoreGeometry&>((flip ? b : a).mGeometry.getGeometry());
            const auto& g=(flip ? a : b).mGeometry.getGeometry();
            if(!sdfContacts.cores.add(geometryCache,sceneShapes.output(),c,g,flip ? y : x,flip ? x : y,
                                      slot,seed(cm,bucket.outputs[slot]),flip)) return false;
            continue;
        }
        auto instance=[&](const PxsShapeCore& shape,PxU32 id) -> SdfInstance {
            return {static_cast<const PxTriangleMeshGeometry&>(shape.mGeometry.getGeometry()),
                    ll.getTransformCache().getTransformCache(id).transform,ll.getContactDistances()[id],
                    id,sdf.indexOf(shape),shape.mMaterialIndex};
        };
        if(!sdfContacts.meshes.add(geometryCache,sceneShapes.output(),instance(a,u.mTransformCache0),
                instance(b,u.mTransformCache1),slot,seed(cm,bucket.outputs[slot]),
                (u.mFlags&PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT)!=0)) return false;
    }
    if(!sdfContacts.run(sdf,geometryCache,sceneShapes.output(),buffers[MeshMaterials],materials,getLengthScale()))
        return false;
    for(PxU32 i=0;i<sdfPairs.size();++i)
        firstSolver[sdfPairs.slots[i]]=regularSlots()+sdfContacts.location(i).patch;
    return true;
}

bool SceneDynamics::collideMeshes(PxU32 materials)
{
    if(!geometryCache.prepare()) { fail("GPU mesh cooking data"); return false; }
    if(!collideSdf(materials)) { fail("SDF mesh contact generation"); return false; }
    const PxU32 n=meshes.size();
    if(!meshQueries.begin(n)) return false;
    if(!n)
    {
        previousMesh={};
        // Particle-only meshes share the primitive submission below. Keep
        // the old allocation alive through that fence, including relocation.
        if(!sdfPairs.size() && geometryCache.size()) return true;
        return geometryCache.publish();
    }
    if(!meshReady)
    {
        static const PxU32 code[]={
#include "MeshImpulses.inl"
        };
        if(!mesh.init() || !meshForces.create(code,sizeof(code),sizeof(ImpulseParams),3)) return false;
        meshReady=true;
    }
    if(!reserve(MeshMaterials,PxU64(materials)*sizeof(PrimitiveMaterial),true) ||
       !reserve(MeshChanges,ContactChanges::bytes(n),true)) return false;
    bool extended=false,polytopes=false;
    auto* mats=static_cast<PrimitiveMaterial*>(buffers[MeshMaterials].mapped);
    auto collect=[&](const PxsShapeCore& core,PxU32 id) -> bool
    {
        if(meshQueries.find(id)!=PX_MAX_U32) return true;
        if(id>=bounds.size() || core.mMaterialIndex>=materials) return false;
        const auto& g=core.mGeometry.getGeometry();
        MeshInstance s={};
        s.id=id;
        s.material=core.mMaterialIndex;
        s.distance=ll.getContactDistances()[id];
        const auto& mat=*ll.getMaterialManager()->getMaterial(s.material);
        mats[s.material]={mat.dynamicFriction,mat.staticFriction,mat.restitution,mat.damping,
            PxU32(mat.flags),mat.fricCombineMode,mat.restCombineMode,mat.dampingCombineMode};
        const bool surface=isSurface(g.getType());
        if(surface)
        {
            auto* data=surfaceData(g);
            s.base=geometryCache.base(data);
            s.prior=geometryCache.previous(data);
            if(g.getType()==PxGeometryType::eHEIGHTFIELD)
            {
                const auto& hf=static_cast<const PxHeightFieldGeometry&>(g);
                s.scale={hf.rowScale,hf.heightScale,hf.columnScale,
                         hf.heightField->getFlags().isSet(PxHeightFieldFlag::eNO_BOUNDARY_EDGES) ? 1.f : 0.f};
                s.rotation.w=1;
            }
            else
            {
                const auto& scale=static_cast<const PxTriangleMeshGeometry&>(g).scale;
                s.scale=pack(scale.scale);
                const auto& meshGeometry=static_cast<const PxTriangleMeshGeometry&>(g);
                s.extentHeight=pack(meshGeometry.triangleMesh->getLocalBounds().getExtents().multiply(scale.scale));
                s.rotation=pack(scale.rotation);
            }
        }
        else if(g.getType()==PxGeometryType::ePLANE)
        {
            extended=true;
            s.base=s.prior=MeshQuery::plane;
        }
        else if(g.getType()==PxGeometryType::eBOX)
        {
            extended=polytopes=true;
            s.base=s.prior=PX_MAX_U32;
            s.rotation.w=1;
            s.scale=s.extentHeight=pack(static_cast<const PxBoxGeometry&>(g).halfExtents);
        }
        else if(g.getType()==PxGeometryType::eCONVEXMESH)
        {
            extended=polytopes=true;
            const auto& geo=static_cast<const PxConvexMeshGeometry&>(g);
            const auto& hull=static_cast<const Gu::ConvexMesh*>(geo.convexMesh)->getHull();
            s.base=geometryCache.base(geo.convexMesh)+1;
            s.prior=geometryCache.previous(geo.convexMesh)+1;
            s.scale=pack(geo.scale.scale);
            s.rotation=pack(geo.scale.rotation);
            s.extentHeight=pack(hull.mInternal.mInternalExtents.multiply(geo.scale.scale));
            s.centerRadius=pack(hull.mCenterOfMass);
        }
        else if(g.getType()==PxGeometryType::eCAPSULE)
        {
            extended=true;
            const auto& capsule=static_cast<const PxCapsuleGeometry&>(g);
            s.centerRadius.w=capsule.radius;
            s.extentHeight.w=capsule.halfHeight;
        }
        else if(g.getType()==PxGeometryType::eSPHERE)
            s.centerRadius.w=static_cast<const PxSphereGeometry&>(g).radius;
        else return false;
        const auto& pose=ll.getTransformCache().getTransformCache(id).transform;
        return meshQueries.add(s,sceneShapes.output(),pose,surface ? nullptr : bounds.begin()+id);
    };
    for(PxU32 i=0;i<n;i++)
    {
        const auto& cm=*meshes.managers[i];
        const auto& u=cm.getWorkUnit();
        const bool flip=isSurface(u.getGeomType0());
        const PxU32 a=flip ? u.mTransformCache1 : u.mTransformCache0;
        const PxU32 b=flip ? u.mTransformCache0 : u.mTransformCache1;
        if(!collect(*(flip ? u.getShapeCore1() : u.getShapeCore0()),a) ||
           !collect(*(flip ? u.getShapeCore0() : u.getShapeCore1()),b)) return false;
        const auto& out=bucket.outputs[meshes.slots[i]];
        const PxU32 ref=History::read(out).contact;
        const PxU32 slot=ref&meshTag ? ref&~meshTag : 0;
        if(ref==meshTag || !meshQueries.pair({meshQueries.find(a),meshQueries.find(b),cm.getIndex(),slot,
                                             seed(cm,out),PxU32(flip),{}})) return false;
    }
    // The capacity is a reservation, never a contact limit. A failed count
    // reports the exact demand without committing any output or history.
    const PxU64 limit=np.ctx.properties.limits.maxStorageBufferRange;
    const PxU64 fixed=PxU64(n)*(MeshStream::perPair(extended)+meshReportBytes(ll.getCreateAveragePoint()));
    if(fixed>limit) return false;
    const PxU32 available=PxU32((limit-fixed)/MeshStream::perCandidate(extended,polytopes));
    MeshStream stream={geometryCache.buffer(),meshQueries.queries(),buffers[MeshScratch],buffers[MeshOutput],
        geometryCache.size(),n,PxMin(available,PxMax(meshCapacity,8*n)),true,getLengthScale(),previousMesh,
        &buffers[MeshMaterials],materials,&buffers[MeshChanges],extended,polytopes,ll.getCreateAveragePoint()};
    if(!reserve(MeshReadback,sizeof(MeshStatus),true)) return false;
    bool assembled=false;
    for(;;)
    {
        if(!reserve(MeshScratch,stream.scratchBytes()) || !reserve(MeshOutput,stream.candidateBytes()) ||
           !mesh.begin()) return false;
        if(!assembled)
        {
            if((!sdfPairs.size() && !geometryCache.record(mesh.cmd)) ||
               !meshQueries.record(mesh.cmd,sceneShapes.output(),getLengthScale())) return false;
            assembled=true;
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
    if(!meshQueries.publish() || !geometryCache.publish()) return false;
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
        const auto& unit=meshes.managers[i]->getWorkUnit();
        const bool plane=unit.getGeomType0()==PxGeometryType::ePLANE || unit.getGeomType1()==PxGeometryType::ePLANE;
        out.nbContacts=PxU16(loc.count+(padded && !plane ? patches : 0));
        out.contactPatches=loc.count ? report : NULL;
        out.contactPoints=loc.count ? report+offsetof(SphereReport,points) : NULL;
        out.contactForces=loc.count ? reinterpret_cast<PxReal*>(report+meshForcesOffset(padded)) : NULL;
    }
    return active==header.active && points==header.points;
}

bool SceneDynamics::collide(PxU32 existingSize)
{

    auto& order=primitiveOrder;
    const bool clean=!order.dirty.exchange(false,std::memory_order_relaxed);
    bool simple=bucket.count>=4096;
    bool retained=simple && clean && order.pairs==bucket.count && previousPairs==bucket.count &&
                  previousPcmPairs==order.pcm && existingSize==bucket.count;
    // Every early return invalidates the retained block. A notification
    // arriving after the exchange remains pending even if publication succeeds.
    order.pairs=0;
    // Provisional only. Current eligibility and offsets are checked again
    // after the fence. Only the previous device-only class warrants this work.
    bool owners=retained && deviceContacts;
    // In the SDK registry the old list only shrinks between append calls.
    // Refresh (including dominance / rest changes) removes the old manager
    // and re-registers it in the new list. retained requires an empty new
    // list AND the exact old count. Hence there was no removal, swap or
    // refresh of any seeded manager. Check the active identities below.
    bool routed=owners && routeProof==RouteProof::Seed && publishedRouteOffset &&
                routeKeys.size()==bucket.count;
    routeProof=RouteProof::Empty;
    // Only appendContactManagers extends the live list. Refresh and
    // removal shrink it. An empty append with unchanged length proves
    // the previous compact owner list survived. Owners are immutable for
    // that registration. Invalidated body and shape samples also prevent
    // reuse. Never reuse counts, flags, locations or solver writeback.
    const bool keepOwners=owners && order.compactOwners && contactReader.canReuseOwners() &&
                          bodySamplesValid.load(std::memory_order_relaxed);
    order.compactOwners=false;
    if(!contactReader.nextFrame(bucket.count)) return false;
    deviceForceWord=PX_MAX_U32;
    deviceContacts=false;
    coreMeshSlots.clear();
    if(!meshes.reset(bucket.count) || !sdfPairs.reset(bucket.count) ||
       !firstSolver.resize(bucket.count) || !sdfIndices.resize(bucket.count)) return false;
    geometryCache.begin();
    // Collect poses in manager order during classification. Convex hull
    // metadata needs a second visit only when a mesh instance was seen.
    hulls.clear();
    PxU64 instances=0;
    bool hasHulls=false;
    const PxU32 poseLimit=PxMin(bounds.size(),ll.getTransformCache().getTotalSize());
    // Seed refers to one manager per primitive and at most one lane
    // per manager. The previous compact classification also proved identity remap, ownership, both
    // endpoints and history. While this registration survives, a change
    // to a seeded edge binding requires unregister/refresh of that pair.
    // Partition membership is still validated independently in solve().
    const auto& islands=mIslandManager.getAccurateIslandSim();
    const bool registered=routed && keepOwners && islands.mGpuData &&
        !islands.mGpuData->getNbDestroyedPartitionEdges() &&
        order.edges==mIslandManager.getNbEdgeHandles() &&
        order.endpoints==islands.mCpuData.mEdgeNodeIndices.size() &&
        primitives.size()==bucket.count && primitives.managers.size()==bucket.count &&
        order.keys.size()>=bucket.count && order.shapes==scenePoses.count() &&
        !std::memcmp(primitives.managers.begin(),bucket.managers,size_t(bucket.count)*sizeof(PxsContactManager*)) &&
        scenePoses.refreshRegistered(sceneShapes.output(),ll.getTransformCache(),ll.getContactDistances(),poseLimit);
    PxU32 candidates=0,combinedFlags=registered ? order.flags : 0;
#if PX_CHECKED || PX_DEBUG || defined(PX_VK_POSE_PROOF)
    if(registered)
    {
        // Independent legacy walk before recording NP, including the
        // case where the current solve will not be able to replay.
        ScenePoses::Cursor proof;
        PxU32 flags=0;
        const auto& ends=islands.mCpuData.mEdgeNodeIndices;
        for(PxU32 i=0;i<bucket.count;++i)
        {
            using F=PxcNpWorkUnitFlag;
            const auto* cm=bucket.managers[i];
            if(!cm) { fail("registered manager",i); return false; }
            const auto& u=cm->getWorkUnit();
            const auto& k=order.keys[i];
            const auto& key=routeKeys[i];
            const auto current=RouteKey::make(u,key.uid);
            const auto old=History::read(bucket.outputs[i]);
            const PxU32 a=u.mTransformCache0,b=u.mTransformCache1,e=u.mEdgeIndex;
            if(!(u.mFlags&F::eDETECT_DISCRETE_CONTACT) ||
               (u.mFlags&(F::eMODIFIABLE_CONTACT|F::eARTICULATION_BODY0|F::eARTICULATION_BODY1)) ||
               a>=poseLimit || b>=poseLimit || a!=(k.first>>2) || b!=(k.second>>2) ||
               PxU32(u.getGeomType0())!=(k.first&3u) || PxU32(u.getGeomType1())!=(k.second&3u) ||
               firstSolver[i]!=i || primitives.slots[i]!=i || old.contact!=i+1 ||
               old.friction!=(key.uid==PX_MAX_U32 ? 0u : i+1) ||
               std::memcmp(&key,&current,sizeof(key)) || PxsContactManagerBase::computeIndexFromId(u.mNpIndex)!=i ||
               e>=mIslandManager.getNbEdgeHandles() || PxU64(e)*2+1>=ends.size() ||
               mIslandManager.getContactManager(e)!=cm ||
               ((u.mFlags&F::eDYNAMIC_BODY0) && !ends[2*e].isValid()) ||
               ((u.mFlags&F::eDYNAMIC_BODY1) && !ends[2*e+1].isValid()) ||
               !scenePoses.refreshOne(proof,sceneShapes.output(),ll.getTransformCache(),ll.getContactDistances(),a,k.range0) ||
               !scenePoses.refreshOne(proof,sceneShapes.output(),ll.getTransformCache(),ll.getContactDistances(),b,k.range1))
            {
                fail("registered primitive order",i);
                return false;
            }
            flags|=u.mFlags;
        }
        if(!scenePoses.finishRefresh(proof) || flags!=combinedFlags)
        {
            fail("registered pose table");
            return false;
        }
#if defined(PX_VK_POSE_PROOF)
        std::fprintf(stderr,"pose verified %u shapes %u\n",bucket.count,scenePoses.count());
#endif
    }
#endif
    if(!registered && !primitives.reset(bucket.count)) return false;
    if(retained && !registered)
    {
        ScenePoses::Cursor cursor;
        auto& transforms=ll.getTransformCache();
        const float* distances=ll.getContactDistances();
        const auto& cache=sceneShapes.output();
        for(PxU32 i=0;i<bucket.count;++i)
        {
            if(i+8<bucket.count) PxPrefetchLine(&bucket.managers[i+8]->getWorkUnit());
            auto* cm=bucket.managers[i];
            const auto& u=cm->getWorkUnit();
            const auto& k=order.keys[i];
            const auto old=History::read(bucket.outputs[i]);
            const PxU32 a=u.mTransformCache0,b=u.mTransformCache1;
            if(!(u.mFlags&PxcNpWorkUnitFlag::eDETECT_DISCRETE_CONTACT) ||
               (u.mFlags&PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT) ||
               a>=poseLimit || b>=poseLimit || a!=(k.first>>2) || b!=(k.second>>2) ||
               PxU32(u.getGeomType0())!=(k.first&3u) || PxU32(u.getGeomType1())!=(k.second&3u) ||
               old.contact!=i+1 ||
               !scenePoses.refreshOne(cursor,cache,transforms,distances,a,k.range0) ||
               !scenePoses.refreshOne(cursor,cache,transforms,distances,b,k.range1))
            {
                retained=false;
                break;
            }
            if(owners)
            {
                // The ordinary capture path uses these exact graph
                // endpoints for linked non-articulation managers.
                // Keep every core lookup on its original slow path.
                using Flags=PxcNpWorkUnitFlag;
                const auto& ends=mIslandManager.getAccurateIslandSim().mCpuData.mEdgeNodeIndices;
                const PxU32 edge=u.mEdgeIndex;
                // UIDs and edge heads are unchanged iff the subsequent
                // partition update certifies no graph writes. NP identity
                // also excludes a new/pending manager. The graph owner is
                // checked immediately below for every dense manager.
                if(routed)
                    routed=old.friction==(routeKeys[i].uid==PX_MAX_U32 ? 0u : i+1) &&
                           PxsContactManagerBase::computeIndexFromId(u.mNpIndex)==i &&
                           edge<mIslandManager.getNbEdgeHandles();
                owners=!(u.mFlags&(Flags::eARTICULATION_BODY0|Flags::eARTICULATION_BODY1)) &&
                       PxU64(edge)*2+1<ends.size() && mIslandManager.getContactManager(edge)==cm;
                if(owners)
                {
                    const bool d0=(u.mFlags&Flags::eDYNAMIC_BODY0)!=0,d1=(u.mFlags&Flags::eDYNAMIC_BODY1)!=0;
                    const PxNodeIndex nodeA=d0 ? ends[2*edge] : PxNodeIndex();
                    const PxNodeIndex nodeB=d1 ? ends[2*edge+1] : PxNodeIndex();
                    owners=(!d0 || nodeA.isValid()) && (!d1 || nodeB.isValid());
                    if(owners && !keepOwners)
                    {
                        PxContactModifyPair pair;
                        gPxvOffsetTable.fillPairPointers(pair,u.getShapeCore0(),u.getShapeCore1(),
                                                       u.mRigidCore0,u.mRigidCore1,d0,d1);
                        contactReader.stageOwner(i,u.mTransformCache0,u.mTransformCache1,nodeA.getInd(),nodeB.getInd(),
                                                 PxU64(size_t(pair.actor[0])),PxU64(size_t(pair.actor[1])));
                    }
                }
            }
            firstSolver[i]=i;
            primitives.add(i,cm);
            combinedFlags|=u.mFlags;
        }
        retained=retained && scenePoses.finishRefresh(cursor);
        if(!retained)
        {
            // The provisional branch never publishes, issues callbacks
            // or updates history. Discard the prefix and classify afresh.
            combinedFlags=0;
            if(!primitives.reset(bucket.count)) return false;
        }
    }
    if(!retained) scenePoses.begin();
    if(!retained) for(PxU32 i=0;i<bucket.count;i++)
    {
        if(i+8<bucket.count) PxPrefetchLine(&bucket.managers[i+8]->getWorkUnit());
        PxsContactManager* cm=bucket.managers[i];
        const PxcNpWorkUnit& u=cm->getWorkUnit();
        combinedFlags|=u.mFlags;
        // FEM cloths use triangle mesh geometry, but their deformed
        // vertices and contact rows belong to the surface solver.
        if(u.getGeomType0()==PxGeometryType::eTETRAHEDRONMESH || u.getGeomType1()==PxGeometryType::eTETRAHEDRONMESH ||
           (u.getGeomType0()==PxGeometryType::eTRIANGLEMESH &&
            (u.getShapeCore0()->mShapeCoreFlags&PxShapeCoreFlag::eDEFORMABLE_SURFACE_SHAPE)) ||
           (u.getGeomType1()==PxGeometryType::eTRIANGLEMESH &&
            (u.getShapeCore1()->mShapeCoreFlags&PxShapeCoreFlag::eDEFORMABLE_SURFACE_SHAPE)))
        {
            firstSolver[i]=PX_MAX_U32;
            bucket.outputs[i]={};
            continue;
        }
        if(u.getGeomType0()==PxGeometryType::ePARTICLESYSTEM || u.getGeomType1()==PxGeometryType::ePARTICLESYSTEM)
        {
            if(!particles.collect(*cm,ll,i>=existingSize)) { fail("particle shape pair",i); return false; }
            firstSolver[i]=PX_MAX_U32;
            bucket.outputs[i]={};
            continue;
        }
        if(!(u.mFlags&PxcNpWorkUnitFlag::eDETECT_DISCRETE_CONTACT))
        {
            // The filter can disable both tests without suppressing a pair.
            // Leave the interaction alive for refiltering. A sweep-only
            // pair is reported separately by Sc::Scene::updateCCDMultiPass.
            firstSolver[i]=PX_MAX_U32;
            bucket.outputs[i]={};
            continue;
        }
        const bool flip=isSurface(u.getGeomType0());
        if((u.getGeomType0()==PxGeometryType::eTRIANGLEMESH && u.getGeomType1()==PxGeometryType::eHEIGHTFIELD) ||
           (u.getGeomType1()==PxGeometryType::eTRIANGLEMESH && u.getGeomType0()==PxGeometryType::eHEIGHTFIELD))
        {
            // In 5.9.1 cndCaseMeshHeightfield routes rigid pairs to
            // PxcInvalidContactPair. The unused triangle-heightfield CUDA
            // kernel tests a plane. Preserve filtering and report no touch.
            firstSolver[i]=PX_MAX_U32;
            bucket.outputs[i]={};
            bucket.outputs[i].statusFlag=PxU8(ContactEvents::initialState(*cm,-1,0)>>16);
            cm->getWorkUnit().mStatusFlags=PxU8(bucket.outputs[i].statusFlag & ~PxsContactManagerStatusFlag::eSTATIC_OR_KINEMATIC);
            continue;
        }
        if(u.mFlags&PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT) ++candidates;
        if(!flip && !isSurface(u.getGeomType1()))
        {
            firstSolver[i]=primitives.size();
            primitives.add(i,cm);
            hasHulls|=u.getGeomType0()==PxGeometryType::eCONVEXMESH || u.getGeomType1()==PxGeometryType::eCONVEXMESH;
            for(PxU32 side=0;side<2;++side)
            {
                const PxU32 id=side ? u.mTransformCache1 : u.mTransformCache0;
                if(id>=poseLimit) return false;
                const PxTransform& pose=ll.getTransformCache().getTransformCache(id).transform;
                const PxU32 before=scenePoses.count();
                if(!scenePoses.collect(sceneShapes.output(),id,pose,ll.getContactDistances()[id])) return false;
                if(scenePoses.count()!=before && (side ? u.getGeomType1() : u.getGeomType0())==PxGeometryType::eCONVEXMESH)
                    ++instances;
            }
            if(simple) simple=u.getGeomType0()<=PxGeometryType::eBOX && u.getGeomType1()<=PxGeometryType::eBOX;
            continue;
        }
        if(u.getGeomType0()==PxGeometryType::eTRIANGLEMESH && u.getGeomType1()==PxGeometryType::eTRIANGLEMESH)
        {
            if(!geometryCache.collect(surfaceData(u.getShapeCore0()->mGeometry.getGeometry())) ||
               !geometryCache.collect(surfaceData(u.getShapeCore1()->mGeometry.getGeometry()))) return false;
            sdfIndices[i]=sdfPairs.size();
            sdfPairs.add(i,cm);
            continue;
        }
        const auto primitiveType=flip ? u.getGeomType1() : u.getGeomType0();
        if(primitiveType==PxGeometryType::eCONVEXCORE)
        {
            const auto* meshCore=flip ? u.getShapeCore0() : u.getShapeCore1();
            if(!geometryCache.collect(surfaceData(meshCore->mGeometry.getGeometry()))) return false;
            if(coreMeshSlots.size()==coreMeshSlots.capacity() &&
               !coreMeshSlots.reserve(PxMax(8u,2*coreMeshSlots.size()))) return false;
            coreMeshSlots.pushBack(i);
            continue;
        }
        if(primitiveType!=PxGeometryType::eSPHERE && primitiveType!=PxGeometryType::eCAPSULE &&
           primitiveType!=PxGeometryType::eBOX && primitiveType!=PxGeometryType::eCONVEXMESH &&
           !(primitiveType==PxGeometryType::ePLANE && (flip?u.getGeomType0():u.getGeomType1())==PxGeometryType::eTRIANGLEMESH))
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
    // All three streams publish compact patches without internal face indices.
    // Keep each dispatch contiguous and preserve manager order within a type.
    const PxGeometryType::Enum types[]={PxGeometryType::eTRIANGLEMESH,PxGeometryType::eHEIGHTFIELD};
    for(auto type:types)
    for(PxU32 slot:coreMeshSlots)
    {
        const auto& unit=bucket.managers[slot]->getWorkUnit();
        if(unit.getGeomType0()!=type && unit.getGeomType1()!=type) continue;
        sdfIndices[slot]=sdfPairs.size();
        sdfPairs.add(slot,bucket.managers[slot]);
    }
    if(PxU64(primitives.size())+4*PxU64(meshes.size())>PX_MAX_U32/24) return false;
    const PxU32 n=primitives.size();
    for(PxU32 i=0;i<meshes.size();i++) firstSolver[meshes.slots[i]]=n+4*i;
    const PxU32 materials=bucket.count ? ll.getMaterialManager()->getMaxSize() : 0;
    PrimitiveStream stream={buffers[NpDeviceInput],buffers[Poses],buffers[Contacts],buffers[NpDeviceStatus],
        n,0,materials,0,0,&buffers[DeviceChanges],&buffers[DeviceReports],true,previousPairs};
    static_assert(PxGeometryType::eCONVEXMESH==5,"convex shader type");
    if(hasHulls) for(PxU32 i=0;i<n;++i)
    {
        const PxcNpWorkUnit& u=primitives.managers[i]->getWorkUnit();
        const PxU32 a=u.getGeomType0(),b=u.getGeomType1();
        if(a!=PxGeometryType::eCONVEXMESH && b!=PxGeometryType::eCONVEXMESH) continue;
        const PxU32 other=a==PxGeometryType::eCONVEXMESH ? b : a;
        if(other==PxGeometryType::eBOX || other==PxGeometryType::eCONVEXMESH)
            ++stream.polyPairs;
        else if(other!=PxGeometryType::ePLANE && other!=PxGeometryType::eSPHERE && other!=PxGeometryType::eCAPSULE &&
                other!=PxGeometryType::eCONVEXCORE)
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
        }
        if(other!=PxGeometryType::eCONVEXCORE) ++stream.hullPairs;
    }
    // One transform cache entry identifies one shape instance. Reuse its
    // index for geometry too, including the per-instance hull rotation.
    stream.shapes=scenePoses.count();
    const PxU64 bytes=PxU64(n)*sizeof(PrimitivePair)+PxU64(stream.shapes)*sizeof(PrimitiveShape)+
                      PxU64(materials)*sizeof(PrimitiveMaterial)+((PxU64(n)+1)/2)*16;
    const PxU64 records=PxU64(hulls.size())+instances;
    const PxU64 inputBytes=bytes+records*sizeof(HullRecord);
    if(inputBytes>np.ctx.properties.limits.maxStorageBufferRange) return false;
    stream.hullRecords=PxU32(records);
    stream.pcmPairs=stream.hullPairs;
    stream.transforms=scenePoses.count();
    const PxU32 hostShapes=stream.shapes-scenePoses.residentCount();
    bool cacheable=simple && n==bucket.count && !candidates && !records && materials!=0;
    retained=retained && cacheable && hostShapes==order.host && stream.shapes==order.shapes &&
             materials==order.used.size() && buffers[Input].mapped && buffers[Input].size>=inputBytes &&
             buffers[NpDeviceInput].handle && buffers[NpDeviceInput].size>=inputBytes;
    if(cacheable && !retained)
    {
        if(order.keys.size()<n && !order.keys.resize(n+n/2)) cacheable=false;
        if(cacheable && !order.used.resize(materials)) cacheable=false;
        if(cacheable) PxMemZero(order.used.begin(),materials);
    }
    if(!reserve(Input,inputBytes,true) || !reserve(NpDeviceInput,inputBytes) || !reserve(Poses,scenePoses.bytes()) || !reserve(PoseUpload,scenePoses.uploadBytes(),true) ||
       !reserve(Changes,ContactChanges::dataBytes(n),true) || !reserve(DeviceChanges,ContactChanges::bytes(n))) return false;
    pointLimit=stream.pcmPairs || meshes.size() || sdfPairs.size() ? 6 : 2;
    HullRecord* geometry=reinterpret_cast<HullRecord*>(static_cast<PxU8*>(buffers[Input].mapped)+bytes);
    hulls.copyTo(geometry);
    PxU32 rotation=hulls.size();
    PrimitivePair* pairs=static_cast<PrimitivePair*>(buffers[Input].mapped);
    PrimitiveShape* shapes=reinterpret_cast<PrimitiveShape*>(pairs+n);
    PrimitiveMaterial* mats=reinterpret_cast<PrimitiveMaterial*>(shapes+stream.shapes);
    const auto materialAt=[&](PxU32 idx)
    {
        const PxsMaterialCore& m=*ll.getMaterialManager()->getMaterial(idx);
        return PrimitiveMaterial{m.dynamicFriction,m.staticFriction,m.restitution,m.damping,
            PxU32(m.flags),m.fricCombineMode,m.restCombineMode,m.dampingCombineMode};
    };
    bool copyMaterials=false;
    if(retained)
    {
        // Exact identity permits the existing in-place history mode.
        // Every ID was validated against its own previous slot, so neither
        // a new seed nor a duplicate old slot can be present.
        stream.remap=false;
        stream.previousPairs=0;
        stream.pcmPairs=order.pcm;
        pointLimit=order.points;
        // Shared material properties can change without a shape edit.
        // The host mirror is coherent and survives with the device copy.
        for(PxU32 idx=0;idx<materials;++idx) if(order.used[idx])
        {
            const PrimitiveMaterial current=materialAt(idx);
            if(std::memcmp(&current,mats+idx,sizeof(current))==0) continue;
            mats[idx]=current;
            copyMaterials=true;
        }
    }
    // collect() numbers first encounters consecutively within each range.
    PxU32 nextHost=0,nextDevice=hostShapes,lastMaterial=PX_MAX_U32;
    PrimitiveRemap* remap=reinterpret_cast<PrimitiveRemap*>(mats+materials);
    if(!retained) for(PxU32 i=0;i<n;++i)
    {
        if(i+12<n) PxPrefetchLine(&primitives.managers[i+12]->getWorkUnit());
        if(i+6<n)
        {
            const auto& ahead=primitives.managers[i+6]->getWorkUnit();
            PxPrefetchLine(&ahead.getShapeCore0()->mGeometry);
            PxPrefetchLine(&ahead.getShapeCore1()->mGeometry);
        }
        const PxsContactManager& cm=*primitives.managers[i];
        const PxcNpWorkUnit& u=cm.getWorkUnit();
        if(u.getGeomType0()==PxGeometryType::eBOX && u.getGeomType1()==PxGeometryType::eBOX) pointLimit=6;
        const PxU32 lo=PxMin(u.getGeomType0(),u.getGeomType1()),hi=PxMax(u.getGeomType0(),u.getGeomType1());
        if(hi==PxGeometryType::eCONVEXCORE || lo==PxGeometryType::eCONVEXCORE)
        {
            pointLimit=6;
            if(lo!=PxGeometryType::ePLANE) ++stream.corePairs;
        }
        if(hi==PxGeometryType::eBOX && (lo==PxGeometryType::ePLANE || lo==PxGeometryType::eCAPSULE))
        {
            ++stream.pcmPairs;
            pointLimit=6;
        }
        const PxU32 a=scenePoses.transform(u.mTransformCache0),b=scenePoses.transform(u.mTransformCache1);
        pairs[i]={a,b,a,b};
        if(cacheable) order.keys[i]=PrimitiveOrder::key(u,scenePoses);
        for(PxU32 j=0;j<2;++j)
        {
            const PxU32 idx=j ? b : a;
            PxU32& next=idx<hostShapes ? nextHost : nextDevice;
            if(idx<next) continue;
            if(idx!=next) return false;
            ++next;
            const PxsShapeCore& core=*(j ? u.getShapeCore1() : u.getShapeCore0());
            if(!packShape(shapes[idx],core) || core.mMaterialIndex>=materials) return false;
            if(shapes[idx].type==PxGeometryType::eCONVEXMESH &&
               (rotation>=stream.hullRecords || !hulls.instance(shapes[idx],static_cast<const PxConvexMeshGeometry&>(core.mGeometry.getGeometry()),
                               geometry,rotation++))) return false;
            if(core.mMaterialIndex==lastMaterial) continue;
            lastMaterial=core.mMaterialIndex;
            if(cacheable) order.used[lastMaterial]=1;
            mats[lastMaterial]=materialAt(lastMaterial);
        }
        const PxsContactManagerOutput& out=bucket.outputs[primitives.slots[i]];
        const History h=History::read(out);
        const bool keep=h.contact && !(h.contact&meshTag);
        remap[i]={keep ? h.contact-1 : PX_MAX_U32,keep ? 0 : seed(cm,out)};
    }
    if(!retained && (nextHost!=hostShapes || nextDevice!=stream.shapes || rotation!=records)) return false;
    stream.pointLimit=pointLimit;
    stream.averagePoint=ll.getCreateAveragePoint();
    stream.previousPcmPairs=stream.pcmPairs ? previousPcmPairs : 0;
    stream.lengthScale=getLengthScale();
    if(!reserve(NpStatus,4,true) || !reserve(NpDeviceStatus,stream.statusBytes())) return false;
    if(!collideMeshes(materials)) return false;
    const PxU64 sdfBase=ContactChanges::reportBytes(n,pointLimit)+
        PxU64(meshes.size())*meshReportBytes(ll.getCreateAveragePoint());
    if(sdfBase+sdfContacts.reportBytes()>np.ctx.properties.limits.maxStorageBufferRange ||
       !reserve(Reports,sdfBase+sdfContacts.reportBytes(),true)) return false;
    const PxU64 primBytes=ContactChanges::reportBytes(n,pointLimit);
    // The output bit covers point notifications, debug contacts and
    // modification (ScShapeInteraction::updateState/createManager).
    // Check the live render scale as well. PVD iterators are independent
    // of pair flags. Keep all host reports in builds that can use them.
    using U=PxcNpWorkUnitFlag;
    const PxU32 hostFlags=U::eOUTPUT_CONTACTS|U::eMODIFIABLE_CONTACT|U::eFORCE_THRESHOLD|
                          U::eDETECT_CCD_CONTACTS|U::eARTICULATION_BODY0|U::eARTICULATION_BODY1;
    deviceContacts=allowDeviceContacts && n>=4096 && n==bucket.count && !candidates &&
                   !(combinedFlags&hostFlags) && !ll.getRenderScale() &&
                   !surfaces.registered() && !volumes.registered() && !particles.systems.size();
#if PX_SUPPORT_PVD || PX_SUPPORT_OMNI_PVD
    deviceContacts=false;
#endif
    stream.verifyDeviceReports=deviceContacts;
    if(!reserve(DeviceReports,primBytes)) return false;
    const PxU64 contactBytes=stream.contactBytes();
    Buffer old;
    if(buffers[Contacts].size<contactBytes)
        PxSwap(old,buffers[Contacts]);
    bool ok=reserve(Contacts,contactBytes) && np.begin();
    if(ok && inputBytes && (!retained || copyMaterials))
    {
        const VkDeviceSize offset=retained ? VkDeviceSize(n)*sizeof(PrimitivePair)+
            VkDeviceSize(stream.shapes)*sizeof(PrimitiveShape) : 0;
        const VkBufferCopy inputCopy={offset,offset,retained ? VkDeviceSize(materials)*sizeof(PrimitiveMaterial) : inputBytes};
        vkCmdCopyBuffer(np.cmd,buffers[Input].handle,buffers[NpDeviceInput].handle,1,&inputCopy);
    }
    if(ok && old.handle && previousPairs)
    {
        makeVisible(np.cmd);
        const PxU64 keep=primitiveContactBytes(previousPairs,stream.previousPcmPairs ? 6 : 2,stream.previousPcmPairs);
        const VkBufferCopy copy={0,0,keep};
        vkCmdCopyBuffer(np.cmd,old.handle,buffers[Contacts].handle,1,&copy);
    }
    const bool particleMeshes=!meshes.size() && !sdfPairs.size() && geometryCache.size();
    if(ok && particleMeshes) ok=geometryCache.record(np.cmd);
    // A rigid SDF pair already prepared the shared atlas in collideSdf.
    const bool particleFields=particles.needsAtlas && !sdfContacts.meshes.managerCount();
    if(ok && particleFields) ok=sdf.recordAtlas(np.cmd);
    ok=ok && scenePoses.record(np.cmd,sceneShapes.output(),buffers[PoseUpload],buffers[Poses]) && np.record(np.cmd,stream);
    if(ok && meshes.size())
    {
        makeVisible(np.cmd);
        const VkBufferCopy copy={previousMesh.offset+PxU64(meshes.size())*sizeof(SphereManifold),
            ContactChanges::reportBytes(n,pointLimit),PxU64(meshes.size())*meshReportBytes(ll.getCreateAveragePoint())};
        vkCmdCopyBuffer(np.cmd,buffers[OldMesh].handle,buffers[Reports].handle,1,&copy);
    }
    if(ok && sdfContacts.patches())
    {
        makeVisible(np.cmd);
        sdfContacts.copyReports(np.cmd,buffers[Reports],sdfBase);
    }
    if(ok)
    {
        // Leave intermediate scan levels and validation atomics on the GPU.
        // Host event publication consumes only the change packet and status.
        makeVisible(np.cmd);
        // Preserve the logical offsets in both buffers. Only the CPU
        // consumers need the SDK patch and point payload after validation.
        if(primBytes && !deviceContacts)
        {
            const VkBufferCopy reportsCopy={0,0,primBytes};
            vkCmdCopyBuffer(np.cmd,buffers[DeviceReports].handle,buffers[Reports].handle,1,&reportsCopy);
        }
        const VkBufferCopy errorWord={0,0,4},eventsCopy={0,0,ContactChanges::dataBytes(n)};
        vkCmdCopyBuffer(np.cmd,buffers[NpDeviceStatus].handle,buffers[NpStatus].handle,1,&errorWord);
        vkCmdCopyBuffer(np.cmd,buffers[DeviceChanges].handle,buffers[Changes].handle,1,&eventsCopy);
    }
    ok=ok && np.finish();
    if(ok && particleMeshes) ok=geometryCache.publish();
    if(ok && particleFields) sdf.publishAtlas();
    old.destroy(np.device);
    if(!ok) return false;
    const PxU32 status=*static_cast<PxU32*>(buffers[NpStatus].mapped);
    if(status) { fail("primitive generation",status); return false; }
    const ContactChangeHeader& header=*static_cast<ContactChangeHeader*>(buffers[Changes].mapped);
    ContactBucket packets[3]={{&header,buffers[Changes].size,primitives.managers.begin(),n,NULL,pointLimit}};
    PxU32 packetCount=1;
    if(meshes.size()) packets[packetCount++]={static_cast<ContactChangeHeader*>(buffers[MeshChanges].mapped),
        buffers[MeshChanges].size,meshes.managers.begin(),meshes.size(),NULL,24};
    if(sdfPairs.size()) packets[packetCount++]=sdfContacts.packet(sdfPairs.managers.begin());
    // Full, ordered primitive bucket only. No callbacks, filtering, CCD,
    // mixed transactions or modified patches can replace the owner/offset
    // mapping between classification and capture. Do not grow the impulse
    // allocation until the normal point in the transaction.
    const auto& impulse=buffers[Impulses];
    const bool compact=owners && retained && deviceContacts &&
        impulse.mapped && impulse.handle && impulse.size>=impulseBytes(0,0) &&
        solverSlots()==n && PxU64(n)*pointLimit==forceSlots();
    const bool dense=compact && header.active==n;
    // A seed owns one lane for each previously touching manager. A
    // change in count invalidates replay, but equal counts alone do
    // not establish that the same managers are still touching.
    routed=routed && compact && laneIds[historyIndex].size()==header.active;
    if(!ContactEvents::bindReports(header,packets[0].bytes,static_cast<PxU8*>(buffers[Reports].mapped),
           buffers[Reports].size,dense ? static_cast<PxReal*>(impulse.mapped) : nullptr,dense ? forceSlots() : 0,
           bucket.outputs,n,pointLimit,dense ? nullptr : primitives.slots.begin(),deviceContacts,
           dense ? impulse.size : 0) || !bindMeshes() ||
       !sdfContacts.bind(bucket.outputs,sdfPairs.slots.begin(),static_cast<PxU8*>(buffers[Reports].mapped)+sdfBase))
        return false;
#if PX_ENABLE_SIM_STATS
    // Count the generated streams before the application's modify callback.
    // Mesh header.active counts pairs, each of which can own several patches.
    PxU32 generatedPoints=header.points+sdfContacts.points();
    PxU32 generatedPatches=header.active+sdfContacts.patches();
    for(PxU32 slot:meshes.slots)
    {
        const auto& out=bucket.outputs[slot];
        generatedPoints+=out.nbContacts;
        generatedPatches+=out.nbPatches;
    }
    peakPoints=PxMax(peakPoints,generatedPoints);
    peakPatches=PxMax(peakPatches,generatedPatches);
#endif
    if(!modify.run(ll,bucket,buffers[Reports],candidates,
                   sdfContacts.meshes.hasEdits() ? &sdfContacts.stream : nullptr,
                   sdfBase+64ull*sdfContacts.patches())) { fail("contact modification"); return false; }
    refresh.clear();
    if(!refresh.reserve(candidates)) return false;
    // Size the extra writeback area by the actual regenerated patch counts.
    // Bind primitive impulse pointers only after the final allocation.
    const PxU64 writebackBytes=impulseBytes(modify.points,modify.owners.size());
    if(writebackBytes>np.ctx.properties.limits.maxStorageBufferRange || !reserve(Impulses,writebackBytes,true)) return false;
    PxReal* forces=static_cast<PxReal*>(buffers[Impulses].mapped);
    if(writebackBytes) PxMemZero(forces,size_t(writebackBytes));
    const auto* locations=reinterpret_cast<const ContactLocation*>(
        reinterpret_cast<const PxU8*>(&header)+ContactChanges::locationOffset(n));
    const PxU32 forceCount=forceSlots()+modify.points;
    PxcNpThreadContext* thread=ll.getNpThreadContext();
    if(!thread) return false;
    ok=events.publish(packets,packetCount,*thread);
    // Touching belongs to the original manifold. Only partition counts follow
    // the callback, including cases where the user ignored every point.
    if(ok && candidates) for(PxU32 j=0;j<events.getNbLostFoundPatchManagers();j++)
    {
        const auto& u=events.getLostFoundPatchManagers()[j]->getWorkUnit();
        if(u.mFlags&PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT)
        {
            const PxU32 index=PxsContactManagerBase::computeIndexFromId(u.mNpIndex);
            if(index>=bucket.count) { ok=false; break; }
            events.getLostFoundPatchOutputCounts()[j].nbPatches=bucket.outputs[index].nbPatches;
        }
    }
    thread->mMaxPatches=0;
    if(compact && !dense)
    {
        // The retained inputs have identity slots; bindReports verified
        // all active offsets and empty sentinels. Materializing an empty
        // entry on later Direct access breaks ownership for the next pass.
        thread->mMaxPatches=header.active ? 1 : 0;
        for(PxU32 i=0;i<n;++i)
        {
            auto& out=bucket.outputs[i];
            const bool touching=locations[i].count!=0;
            if(routed && touching!=(routeKeys[i].uid!=PX_MAX_U32)) routed=false;
            out.contactForces=touching ? forces+locations[i].firstPoint : NULL;
            out.frictionPatches=touching ? reinterpret_cast<PxU8*>(forces+forceCount+13*i) : NULL;
            if(!touching) History{i+1,0}.write(out);
#if PX_ENABLE_SIM_STATS
            const PxU32 a=order.keys[i].first&3u,b=order.keys[i].second&3u;
            ++thread->mDiscreteContactPairs[PxMin(a,b)][PxMax(a,b)];
            thread->mNbDiscreteContactPairsWithContacts+=PxU32(touching);
#endif
        }
        contactReader.commitDense(locations,forceCount);
    }
    else if(dense)
    {
        // bindReports proved one patch for every manager. History.contact
        // was checked against i+1 during classification; no empty patch
        // can clear friction history. Keep those exact words untouched.
        PX_ASSERT(!candidates && !modify.points && !modify.owners.size() && forceCount==forceSlots());
        contactReader.commitDense(locations,forceCount);
        thread->mMaxPatches=1;
#if PX_ENABLE_SIM_STATS
        for(PxU32 i=0;i<n;++i)
        {
            const PxU32 a=order.keys[i].first&3u,b=order.keys[i].second&3u;
            ++thread->mDiscreteContactPairs[PxMin(a,b)][PxMax(a,b)];
        }
        thread->mNbDiscreteContactPairsWithContacts+=n;
#endif
    }
    else for(PxU32 i=0;i<bucket.count;++i)
    {
        PxsContactManagerOutput& out=bucket.outputs[i];
        const PxU32 slot=firstSolver[i];
        if(slot==PX_MAX_U32) { contactReader.skip(i); continue; }
        const PxU32 patchCount=getVulkanPatchCount(out);
        thread->mMaxPatches=PxMax(PxU32(thread->mMaxPatches),patchCount);
        const PxcNpWorkUnit& u=bucket.managers[i]->getWorkUnit();
        const bool modified=(u.mFlags&PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT)!=0;
        if(!modified && slot<n && out.nbContacts) out.contactForces=forces+locations[slot].firstPoint;
        const bool field=slot>=regularSlots();
        if(!modified && field && out.nbContacts)
            out.contactForces=forces+pointLimit*regularSlots()+sdfContacts.location(sdfIndices[i]).firstPoint;
        const PxU32 friction=modified && out.nbPatches ? solverSlots()+modify.ranges[i].firstPatch : slot;
        out.frictionPatches=out.nbPatches ? reinterpret_cast<PxU8*>(forces+forceCount+13*friction) : NULL;
        if(!contactReader.capture(mIslandManager,bucket,i,slot>=n && !field,modified,modified ? modify.reports() : buffers[Reports],
                                  buffers[Impulses])) { ok=false; break; }
        History h=History::read(out);
        // An edited normal can split a persistent manifold without a raw
        // narrow-phase event. Leave unchanged partition lists in place.
        if(modified && !(u.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE))
        {
            const auto& prior=history[historyIndex];
            if(h.friction>prior.size()) { ok=false; break; }
            if((h.friction ? prior[h.friction-1].count : 0u)!=patchCount) refresh.pushBack(u.mEdgeIndex);
        }
        h.contact=field ? 0 : slot<n ? slot+1 : meshTag|((slot-n)/4+1);
        if(!out.nbPatches) h.friction=0;
        h.write(out);
#if PX_ENABLE_SIM_STATS
        const PxU32 a=u.getGeomType0(),b=u.getGeomType1();
        ++thread->mDiscreteContactPairs[PxMin(a,b)][PxMax(a,b)];
        if(modified && ll.getContactModifyCallback() && out.contactPoints)
            ++thread->mModifiedContactPairs[PxMin(a,b)][PxMax(a,b)];
        thread->mNbDiscreteContactPairsWithContacts+=PxU32(out.nbPatches!=0);
#endif
    }
    ll.putNpThreadContext(thread);
    if(ok && cacheable)
    {
        order.host=hostShapes;
        order.shapes=stream.shapes;
        order.points=pointLimit;
        order.pcm=stream.pcmPairs;
        order.flags=combinedFlags;
        order.edges=mIslandManager.getNbEdgeHandles();
        order.endpoints=islands.mCpuData.mEdgeNodeIndices.size();
        order.compactOwners=compact;
        order.pairs=n;
    }
    previousPairs=n;
    previousPcmPairs=stream.pcmPairs;
    // The identity proof now covers the exact active set, including
    // every empty slot. Owner continuity alone is never a route proof.
    if(ok && routed) routeProof=RouteProof::Dense;
    return ok;
}

PxsRigidBody& bodyAt(const IG::IslandSim& sim,PxU32 node)
{
    return *static_cast<PxsRigidBody*>(sim.getObject(PxNodeIndex(node),IG::Node::eRIGID_BODY_TYPE));
}

// Island order need not follow the SDK pools. Fetch the pointer-bearing
// object before following it to the separately allocated body core.
PX_FORCE_INLINE void prefetchBody(const IG::IslandSim& sim,const TgsBodySlot* slots,PxU32 i,PxU32 total,bool shapes)
{
    if(i+8<total)
    {
        const auto& b=bodyAt(sim,slots[i+8].node);
        PxPrefetchLine(&b.mCore);
        PxPrefetchLine(&b.mAccelScale);
        if(shapes) PxPrefetchLine(reinterpret_cast<const PxU8*>(&b)-Sc::BodySim::getRigidBodyOffset());
    }
    if(i+4<total)
    {
        const auto& c=bodyAt(sim,slots[i+4].node).getCore();
        PxPrefetchLine(&c);
        PxPrefetchLine(&c.linearVelocity);
        PxPrefetchLine(&c.solverWakeCounter);
    }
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
    static_assert((PxU32(PxsRigidBody::eSLEEPING_FLAGS)&~PxU32(PxsRigidBody::eFROZEN))==30u,
                  "Keep SceneBodies download and mirror event masks in sync");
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

template<typename Motion>
void commitMotion(PxsRigidBody& b,const Motion& src,float wake)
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
    c.solverWakeCounter=wake;
    b.mInternalFlags=PxU16((b.mInternalFlags&~PxsRigidBody::eSLEEPING_FLAGS)|
                          (src.flags&PxsRigidBody::eSLEEPING_FLAGS));
}

void commitBody(PxsRigidBody& b,const TgsBodySim& src)
{
    commitMotion(b,src,src.thresholds.y);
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

// Each range is indexed by the current active list. No cache, island,
// or upload table is mutated here. RigidPartition::gather remains the
// authority for validating unique slot ownership before stage/commit.
void SceneDynamics::sampleRange(PxU32 first,PxU32 end)
{
    const auto& sim=mIslandManager.getAccurateIslandSim();
    const auto* active=sim.getActiveNodes(IG::Node::eRIGID_BODY_TYPE);
    const auto count=sim.getNbNodes();
    constexpr PxU32 ahead=8;
    const PxsRigidBody* pending[ahead]={};
    auto lookAhead=[&](PxU32 i)->const PxsRigidBody* {
        const auto id=active[i];
        if(id.index()>=count || id.isArticulation() || sim.getNode(id).mType!=IG::Node::eRIGID_BODY_TYPE ||
           sim.getNode(id).isKinematic()) return nullptr;
        const auto& b=bodyAt(sim,id.index());
        PxPrefetchLine(&b.mCore);
        PxPrefetchLine(&b.mAccelScale);
        PxPrefetchLine(reinterpret_cast<const PxU8*>(&b)-Sc::BodySim::getRigidBodyOffset());
        return &b;
    };
    for(PxU32 i=first;i<PxMin(first+ahead,end);++i) pending[i%ahead]=lookAhead(i);
    for(PxU32 i=first;i<end;++i)
    {
        const auto* b=pending[i%ahead];
        if(i+ahead<end) pending[i%ahead]=lookAhead(i+ahead);
        if(i+4<end && pending[(i+4)%ahead])
        {
            const auto& c=pending[(i+4)%ahead]->getCore();
            PxPrefetchLine(&c);
            PxPrefetchLine(&c.linearVelocity);
            PxPrefetchLine(&c.solverWakeCounter);
        }
        auto& sample=bodySamples[i];
        sample.node=PX_MAX_U32;
        if(!b) continue;
        const PxU32 node=active[i].index();
        TgsBodySim current;
        packBody(current,*b,node<mRigidExternalAccelerations.mArraySize ?
                 mRigidExternalAccelerations.get(node) : PxsRigidBodyExternalAcceleration());
        if(sceneBodies.unchanged(node,current))
        {
            const PxU32 id=sceneBodies.deviceMotion() ? SceneShapes::directSingleElement(*b) : SceneShapes::singleElement(*b);
            sample={node,id,b->getCore().solverIterationCounts,b->getCore().contactReportThreshold};
        }
    }
}

void SceneDynamics::commitRange(PxU32 first,PxU32 end)
{
    const auto& sim=mIslandManager.getAccurateIslandSim();
    const auto* slots=sceneBodies.active();
    if(compactMotion)
    {
        sceneBodies.publishMotion(1+first,1+end,[&](PxU32 i,PxU32 node,const SceneBodies::Result& body) {
            prefetchBody(sim,slots,i,1+end,false);
            commitMotion(bodyAt(sim,node),body,body.wake);
        });
        return;
    }
    sceneBodies.publishRange<false>(1+first,1+end,[&](PxU32 i,PxU32 node,const TgsBodySim& body) {
        prefetchBody(sim,slots,i,1+end,false);
        commitBody(bodyAt(sim,node),body);
    });
}

void SceneDynamics::launchRanges(PxBaseTask* continuation,bool commit)
{
    struct Range final : Cm::Task
    {
        SceneDynamics& scene;
        PxU32 first,end;
        bool publish;
        Range(SceneDynamics& owner,PxU32 begin,PxU32 stop,bool write)
            : Cm::Task(owner.getContextId()),scene(owner),first(begin),end(stop),publish(write) {}
        const char* getName() const override { return publish?"Vk.commitBodies":"Vk.sampleBodies"; }
        void runInternal() override
        {
            if(publish) scene.commitRange(first,end);
            else scene.sampleRange(first,end);
        }
    };
    auto& pool=ll.getTaskPool();
    for(PxU32 i=0;i<bodySamples.size();i+=bodyBlock)
    {
        auto* task=PX_PLACEMENT_NEW(pool.allocate(sizeof(Range)),Range)(*this,i,PxMin(i+bodyBlock,bodySamples.size()),commit);
        task->setContinuation(continuation);
        task->removeReference();
    }
    // Keep the initial reference until all siblings have been submitted.
    // The dispatcher can run any child inline, even on the submitting CPU.
    continuation->removeReference();
}

bool SceneDynamics::schedule(PxLightCpuTask& postPartitioning,PxBaseTask& postSolver,float dt,const PxVec3& gravity)
{
    const auto& sim=mIslandManager.getAccurateIslandSim();
    const PxU32 n=sim.getNbActiveNodes(IG::Node::eRIGID_BODY_TYPE);
    if(n<4096 || !ready || failed() || sim.getNbActiveKinematics() ||
       sim.getNbActiveNodes(IG::Node::eARTICULATION_TYPE) || particles.systems.size() ||
       surfaces.active() || volumes.hasFrame() || !sceneBodies.canSample()) return false;
    const PxU32 workers=postSolver.getTaskManager()->getCpuDispatcher()->getWorkerCount();
    const bool sameSize=n==bodySamples.size();
    if(workers<2 || !bodySamples.resize(n)) return false;
    if(!reader.wait() || !writer.wait())
    {
        fail("rigid staging fence");
        return false;
    }
    // Vulkan uses the SDK CPU controller. Unlike the CUDA path, this task
    // has no continuation until we opt into deferred partition cleanup.
    postPartitioning.setContinuation(&postSolver);
    using SolveTask=Cm::DelegateTask<SceneDynamics,&SceneDynamics::solveSampled>;
    auto* next=PX_PLACEMENT_NEW(ll.getTaskPool().allocate(sizeof(SolveTask)),SolveTask)(getContextId(),this,"Vk.solveSampled");
    next->setContinuation(&postPartitioning);
    postPartitioning.removeReference();
    const PxU32 chunks=2*PxMin(workers,64u);
    bodyBlock=PxMax(1024u,(n+chunks-1)/chunks);
    mDt=dt;
    mGravity=gravity;
    // The SDK task graph and scene write restrictions protect the snapshot.
    // The atomic only coalesces invalidations. Read it after all earlier
    // submissions have published their updates. The gather below still
    // checks each node's slot and current ownership on every frame.
    // Force rows may be retained, cleared, or reset on consecutive
    // frames. Demand a full sample both with external acceleration and
    // on the first frame without it. Inline CPU impulses invalidate at
    // BodySim::updateForces, before the solver task is released.
    const bool reusable=sceneBodies.deviceMotion() ||
                        (stableMirror && !mRigidExternalAccelerations.hasAccelerations());
    if(reusable && sameSize && bodySamplesValid.load(std::memory_order_relaxed))
        next->removeReference();
    else
    {
        sceneShapes.bindSlots(false);
        sceneBodies.restoreMotion(); // sampleRange compares the full expanded record
        bodySamplesValid.store(reusable,std::memory_order_relaxed);
        launchRanges(next,false);
    }
    return true;
}

void SceneDynamics::solveSampled(PxBaseTask* continuation)
{
    const PxVec3 gravity=mGravity;
    updateScene(mDt,gravity);
    if(!commitPending)
    {
        finishSampled(continuation);
        return;
    }
    compactMotion=stableMirror && singleShapeRows && !reportAccelerations &&
                  bodySamplesValid.load(std::memory_order_relaxed);
    using FinishTask=Cm::DelegateTask<SceneDynamics,&SceneDynamics::finishSampled>;
    auto* done=PX_PLACEMENT_NEW(ll.getTaskPool().allocate(sizeof(FinishTask)),FinishTask)(getContextId(),this,"Vk.finishBodies");
    done->setContinuation(continuation);
    launchRanges(done,true);
}

void SceneDynamics::finishSampled(PxBaseTask*)
{
    if(commitPending) sceneBodies.finishRanges(compactMotion);
    else if(stableMirror) invalidateBodySamples();
    bodyBlock=0;
    commitPending=false;
    finishUpdate(mGravity,false,false);
}

bool SceneDynamics::solve()
{
    // A single successful solve consumes this lease. All early exits,
    // alternate paths and recoverable failures invalidate it.
    const bool denseRoutes=routeProof==RouteProof::Dense;
    routeProof=RouteProof::Empty;
    const PxU64 priorRouteOffset=publishedRouteOffset;
    publishedRouteOffset=0;
    if(!bodyBlock) invalidateBodySamples();
    if(!d6Reader.nextFrame()) return false;
    const IG::IslandSim& sim=mIslandManager.getAccurateIslandSim();
    // schedule() waits for pending Direct writes and excludes active links.
    // Here the old list can be retained until the first nonmatching slot.
    const bool sameGraph=sim.consumeSlotLayout();
    const bool priorSlots=sceneShapes.slotsBound();
    bool retainedIds=sceneShapes.begin(bodyBlock && (sceneBodies.deviceMotion() || (stableMirror && !reportAccelerations)) &&
        !sim.getNbActiveNodes(IG::Node::eARTICULATION_TYPE) ? bodySamples.size() : 0);
    for(PxU32 t=IG::Node::eARTICULATION_TYPE+1;t<IG::Node::eTYPE_COUNT;++t)
        if(t!=IG::Node::ePARTICLESYSTEM_TYPE && t!=IG::Node::eDEFORMABLE_VOLUME_TYPE &&
           !(surfaces.registered() && t==IG::Node::eDEFORMABLE_SURFACE_TYPE) && sim.getNbActiveNodes(IG::Node::NodeType(t))) { fail("unsupported node",t); return false; }
    for(PxU32 t=IG::Edge::eCONSTRAINT+1;t<IG::Edge::eEDGE_TYPE_COUNT;++t)
        if(t!=IG::Edge::ePARTICLE_SYSTEM_CONTACT && !(volumes.registered() && t==IG::Edge::eSOFT_BODY_CONTACT) &&
           !(surfaces.registered() && t==IG::Edge::eFEM_CLOTH_CONTACT) && sim.getNbActiveEdges(IG::Edge::EdgeType(t))) { fail("unsupported constraint",t); return false; }
    bool samePartition=false;
    if(!partition.update(events,&bucket,1,refresh.begin(),refresh.size(),&samePartition) || !partition.plan(plan,maxPartitions,&linked))
    {
        fail("contact partition");
        return false;
    }
    const PxU32 n=sim.getNbActiveNodes(IG::Node::eRIGID_BODY_TYPE),start=1+sim.getNbActiveKinematics();
    if(bodyBlock && (start!=1 || n!=bodySamples.size())) return false;
    const PxU32 total=n+start,capacity=sim.getNbNodes(),entries=plan.count()+partition.staticCount();
    const PxU32 jointCount=partition.jointCount();
    const PxU32 linkJointCount=linked.jointLanes.size();
    if(jointCount+linkJointCount!=sim.getNbActiveEdges(IG::Edge::eCONSTRAINT) || jointCount>entries) return false;
    const PxU32 contacts=entries-jointCount;
    const PxU32 solverCount=solverSlots()+modify.owners.size();
    const PxU32 forceCount=forceSlots()+modify.points;
    // CUDA shares the largest iteration counts across all active objects.
    PxU32& pos=particles.positions;
    PxU32& vel=particles.velocities;
    volumes.iterations(pos,vel);
    if(surfaces.hasDynamics() || particles.mixed) pos=PxMax(pos,surfaces.positionIterations());
    if(sim.getNbActiveNodes(IG::Node::eARTICULATION_TYPE))
    {
        const auto* nodes=sim.getActiveNodes(IG::Node::eRIGID_BODY_TYPE);
        for(PxU32 i=0;i<n;++i)
        {
            const PxU32 counts=bodyAt(sim,nodes[i].index()).getCore().solverIterationCounts;
            pos=PxMax(pos,counts&255u);
            vel=PxMax(vel,counts>>8);
        }
    }
    if(!articulations.prepare(sceneShapes,sim,mGravity,mDt,getLengthScale(),!pgs,substeps,
                            mSolveArticulationContactLast,isSleepingDisabled(),pos,vel))
    {
        fail("articulation",articulations.status());
        return false;
    }
    const PxU32 linkCount=linked.ids.size();
    const bool mixed=linkCount>linked.staticCount+linked.selfCount;
    const PxU32 trees=sim.getNbActiveNodes(IG::Node::eARTICULATION_TYPE);
    auto seedBodies=[&]() {
        for(auto it=sceneBodies.newBodies();!it.done();++it)
        {
            const PxU32 node=it->first;
            if(sceneBodies.hasBody(node)) continue;
            TgsBodySim current;
            packBody(current,bodyAt(sim,node),PxsRigidBodyExternalAcceleration());
            if(!sceneBodies.seed(node,current)) return false;
        }
        return true;
    };
    if(!n && sceneBodies.needsSeeds())
    {
        if(!reader.wait() || !writer.wait() || !sceneBodies.prepare(capacity,1,1,false) || !seedBodies() ||
           !solver.begin() || !sceneBodies.upload(solver.cmd) || !solver.finish()) return false;
        sceneBodies.publish();
    }
    if(!n && entries) { fail("invalid rigid pool",linkCount); return false; }
    if(!n && !trees)
    {
        if(linkCount) return false;
        if(particles.mixed)
        {
            // The rigid pool may be empty. Preserve the split between BP
            // prediction, the shared solver pass and validated publication.
            if(!reserve(ParticleLeaves,64ull*particles.systems.size(),true) || !reserve(ParticleStatus,4,true) ||
               (volumes.hasFrame() && !volumes.collect(mIslandManager,ll,sdf))) return false;
            if(particles.predicted ? !solver.begin() : !particles.begin(solver,buffers[ParticleStatus])) return false;
            if(!particles.beginFem(solver,buffers[ParticleLeaves],buffers[ParticleStatus],buffers[ParticleStatus],mGravity,mDt,!pgs,substeps,
                                   capacity,start,&sim)) return false;
            if(surfaces.active())
            {
                if(!surfaces.couple(solver,pos,vel,substeps,volumes.hasFrame()?&volumes:nullptr,&particles,true)) return false;
            }
            else if(!volumes.couple(solver,pos,vel,substeps,&particles,true)) return false;
            if(!solver.finish()) return false;
            PxU32 error=0;
            if(surfaces.active())
            {
                if(!surfaces.run(error))
                {
                    particles.cancel();
                    if(error!=SceneSurfaces::ContactOverflow) { fail("surface and particle solve",error); return false; }
                    femOverflow=true;
                }
                else surfaceCompleted=true;
            }
            else
            {
                if(!volumes.run(error))
                {
                    if(recoverVolumeOverflow()) return true;
                    fail("volume and particle solve",error);
                    return false;
                }
                volumeCompleted=true;
            }
        }
        previousPatches=0;
        laneIds[historyIndex].clear();
        for(PxU32 i=0;i<bucket.count;++i)
        {
            auto& out=bucket.outputs[i];
            History{History::read(out).contact,0}.write(out);
        }
        return true;
    }
    const PxU64 spans=PxU64(n)*plan.slabs();
    const PxU64 base=PxU64(plan.batches())*192,output=base+96*((spans+31)/32);
    if(output>PX_MAX_U32 || contacts>solverCount || linkCount-linkJointCount>solverCount-contacts || contacts>(PX_MAX_U32-modify.points)/(pointLimit+5)) return false;
    PxU32 lanes=1;
    while(lanes<plan.slabs() && lanes<32) lanes*=2;
    const AverageParams p={n,start,mixed?trees:0,plan.slabs(),PxU32(base),PxU32(output),lanes};
    // Modified manifolds get exactly their packet's points. Reserve fixed
    // primitive slots only for the other entries in the partition plan.
    const IG::GPUExternalData& graph=*sim.mGpuData;
    PxU32 gathered=contacts;
    for(PxU32 j=0;j<modify.owners.size();)
    {
        const PxU32 i=modify.owners[j],count=getVulkanPatchCount(bucket.outputs[i]);
        const auto& u=bucket.managers[i]->getWorkUnit();
        if(!count || count>modify.owners.size()-j) return false;
        j+=count;
        if(u.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE) continue;
        if(u.mEdgeIndex>=graph.mFirstPartitionEdges.size()) return false;
        const auto* firstEdge=graph.getFirstPartitionEdge(u.mEdgeIndex);
        if(!firstEdge || firstEdge->isArticulation0() || firstEdge->isArticulation1()) continue;
        if(count>gathered) return false;
        gathered-=count;
    }
    const PxU32 pointCount=pointLimit*gathered+modify.points;
    ContactStream stream={buffers[Rows],pointCount+5*contacts,plan.partitions(),plan.ends(),partition.staticCount(),staticWidth};
    const PxU32 patches=PxU32(stream.patches(p));
    const PxU32 indexCount=laneIds[historyIndex].size();
    const PxU64 sourceBytes=PxU64(total)*sizeof(TgsPrepBody)+PxU64(entries)*sizeof(TgsManifold)+PxU64(pointCount)*sizeof(TgsPoint)+
                            ((PxU64(indexCount)+3)/4)*16;
    // Old lanes, densely ordered link lanes, padded rigid lanes, then
    // one report area in the narrow phase's original manager order.
    const ArticulationInertia::ContactHistory anchors={buffers[Cache],indexCount,0,previousPatches,previousPatches,
        forceCount,solverCount,getFrictionOffsetThreshold(),getCorrelationDistance(),patches};
    const PxU64 forceOffset=anchors.reportOffset(linkCount);
    const bool solving=entries || linkCount;
    const PxU64 limit=np.ctx.properties.limits.maxStorageBufferRange;
    const PxU64 forceBytes=impulseBytes(modify.points,modify.owners.size());
    // Only prescribed body frames, routing metadata and the previous lane IDs
    // originate on the host. The solver generates dynamic frames and point
    // rows, then consumes them repeatedly. Keep these ranges device-local.
    const PxU64 fixedBytes=PxU64(start)*sizeof(TgsPrepBody);
    // For unmodified primitive-only scenes the first dispatch can rebuild
    // an entire manifold from three vectors in the yet unused point range.
    struct alignas(16) Route
    {
        PxU32 a,b,partition,flags;
        PxU32 entry,previous,count,manager;
        float rest,radius,minRadius;
        PxU32 dominance;
    };
    static_assert(sizeof(Route)==48,"TgsPrimitive route layout");
    const bool packed=entries>=4096 && entries==contacts && gathered==contacts && pointLimit>=2 &&
                      !meshes.size() && !sdfPairs.size() && !linkCount && !modify.owners.size();
    const PxU64 manifoldBytesFull=PxU64(entries)*sizeof(TgsManifold);
    const PxU64 inputManifoldBytes=packed ? PxU64(entries)*sizeof(Route) : manifoldBytesFull;
    const PxU64 laneBytes=PxU64(indexCount)*sizeof(PxU32);
    if(bodyBlock && stableMirror && start==1 &&
       n==bodySamples.size() && bodySamplesValid.load(std::memory_order_relaxed))
    {
        // RigidPartition::gather uses exactly this active sequence. Prove
        // that each slot can take stageUnchanged before replacing the old
        // packet. Any mismatch leaves restoreMotion() armed for prepare().
        const auto* active=sim.getActiveNodes(IG::Node::eRIGID_BODY_TYPE);
        sceneBodies.replaceMotion(n,[&](PxU32 i,PxU32 node) {
            return active[i].index()==node && bodySamples[i].node==node;
        });
    }
    bool retainedSlots=false;
    if(!reader.wait() || !writer.wait() ||
       (n ? !sceneBodies.prepare(capacity,start,total,reportAccelerations,surfaces.active() || volumes.hasFrame(),
                                 retainedIds ? &retainedSlots : nullptr) : !prescribed.resize(total)) ||
       sourceBytes>limit || !reserve(Source,sourceBytes) || !reserve(SourceUpload,fixedBytes+inputManifoldBytes+laneBytes,true) ||
       !reserve(Velocities,(output+3*PxU64(total))*16) || !reserve(Refs,spans*4) ||
       !reserve(Active,(PxU64(total)+p.articulations)*((p.slabs+31)/32)*4) || !reserve(Bodies,PxU64(total)*sizeof(TgsBodyData)) ||
       (solving && (forceOffset+forceBytes>limit || !reserve(Cache,forceOffset+forceBytes)))) return false;
    // The first publication swaps the two contact history buffers. Never
    // replace a live history, including when a scene later changes size.
    if(solving && sceneBodies.deviceMotion() && !buffers[OldCache].handle &&
       forceOffset+forceBytes<=32768 && !reserve(OldCache,forceOffset+forceBytes)) return false;
    FrameStream frame={sceneBodies.scene(),buffers[Source],capacity,mDt,substeps,mEnableStabilization,true,
                             reportAccelerations,pgs,frictionEveryIteration,nullptr,true,
                             pgs && !entries && !trees && !mixed && !particles.systems.size() &&
                             !surfaces.active() && !volumes.hasFrame() && start==1 && !base && n>=4096};
    TgsBodySlot* slots=n?sceneBodies.active():prescribed.begin();
    if(retainedSlots)
    {
        // Validate before changing any ownership or publishing iteration
        // counts. A unique inverse slot for each current node plus the
        // exact mapped count proves that no previous entry is left over.
        const auto* active=sim.getActiveNodes(IG::Node::eRIGID_BODY_TYPE);
        const auto* inverse=partition.solverIndices();
        PxU32 positionMax=0,velocityMax=0;
        retainedSlots=partition.nodeCount()==capacity && partition.mappedCount()==n &&
                      bodySamplesValid.load(std::memory_order_relaxed);
        // Only a prior full check can seed this proof. Shape writes,
        // resampling and every begin() consume it. The island tracker
        // covers activation order, reuse, kinematics, merges and splits.
        // The unchanged partition preserves the inverse and interactions.
        // Always check residency afresh (including queued Direct edits).
        const bool reuse=retainedSlots && sameGraph && samePartition && priorSlots;
        if(reuse)
        {
            positionMax=boundPosition;
            velocityMax=boundVelocity;
            for(PxU32 i=1;i<total;++i)
                if(!sceneBodies.canStageUnchanged(slots[i].node)) { retainedSlots=false; break; }
        }
        for(PxU32 i=1;!reuse && retainedSlots && i<total;++i)
        {
            const PxNodeIndex id=active[i-1];
            const PxU32 node=id.index();
            const auto& sample=bodySamples[i-1];
            const auto& h=slots[i];
            if(node>=capacity || id.isArticulation() || inverse[node]!=i || h.node!=node ||
               sample.node!=node || !sceneBodies.canStageUnchanged(node) ||
               sim.getNode(id).mType!=IG::Node::eRIGID_BODY_TYPE || sim.getNode(id).isKinematic() ||
               h.interactions!=partition.interactions(node) || h.staticTouches!=sim.getIslandStaticTouchCount(id) ||
               std::memcmp(&h.reportThreshold,&sample.reportThreshold,sizeof(float)) ||
               !sceneShapes.sameSingle(i-1,sample.shape,node))
            {
                retainedSlots=false;
                break;
            }
            positionMax=PxMax(positionMax,sample.iterations&255u);
            velocityMax=PxMax(velocityMax,sample.iterations>>8);
        }
        if(retainedSlots)
        {
            boundPosition=positionMax;
            boundVelocity=velocityMax;
            pos=PxMax(pos,positionMax);
            vel=PxMax(vel,velocityMax);
        }
        else PxMemZero(slots,size_t(total)*sizeof(TgsBodySlot));
    }
    if(!retainedSlots && !partition.gather(slots,total,start,n)) return false;
    frame.retainedMap=retainedSlots;
    TgsPrepBody* frames=static_cast<TgsPrepBody*>(buffers[SourceUpload].mapped);
    PxMemZero(frames,start*sizeof(TgsPrepBody));
    slots[0].reportThreshold=PX_MAX_F32;
    frames[0].rotation.w=1;
    frames[0].maxImpulse=PX_MAX_F32;
    frames[0].angularClamp.w=-PX_MAX_F32;
    // schedule() excludes kinematics, links and coupled systems. Each
    // successful collectSingle appends one unique, owner-checked ID in
    // active slot order. A single exceptional slot disables bulk publish.
    bool allSingle=bodyBlock && (sceneBodies.deviceMotion() || stableMirror);
    for(PxU32 i=retainedSlots ? total : 1;i<total;++i)
    {
        const PxU32 node=slots[i].node;
        if(bodyBlock)
        {
            const auto& sample=bodySamples[i-1];
            if(sample.node==node && sceneBodies.canStageUnchanged(node))
            {
                slots[i].reportThreshold=sample.reportThreshold;
                pos=PxMax(pos,sample.iterations&255u);
                vel=PxMax(vel,sample.iterations>>8);
                if(!sceneBodies.stageUnchanged(i)) return false;
                if(retainedIds)
                {
                    if(sceneShapes.sameSingle(i-1,sample.shape,node)) continue;
                    sceneShapes.keepPrefix(i-1);
                    retainedIds=false;
                }
                if(!sceneShapes.collectSingle(sample.shape,node))
                {
                    allSingle=false;
                    if(!sceneShapes.collect(bodyAt(sim,node),node)) return false;
                }
                continue;
            }
            if(retainedIds)
            {
                sceneShapes.keepPrefix(i-1);
                retainedIds=false;
            }
            allSingle=false;
            // New slot, reset or previous edit. Repack now and resample
            // next time rather than treating a stale slot as reusable.
            if(sceneBodies.deviceMotion()) invalidateBodySamples();
        }
        else prefetchBody(sim,slots,i,total,true);
        const PxsRigidBody& b=bodyAt(sim,node);
        const PxsBodyCore& c=b.getCore();
        slots[i].reportThreshold=c.contactReportThreshold;
        if(i<start)
        {
            frames[i].position=pack(c.body2World.p,pgs && (c.mFlags&PxRigidBodyFlag::eENABLE_SPECULATIVE_CCD) ? 1.f : 0.f);
            frames[i].rotation=pack(c.body2World.q);
            frames[i].linearMass=pack(c.linearVelocity);
            frames[i].angularClamp=pack(c.angularVelocity,c.maxPenBias);
            frames[i].maxImpulse=c.maxContactImpulse;
            frames[i].slop=c.offsetSlop;
            frames[i].kinematic=1;
            frames[i].kinematicLocks=c.lockFlags;
        }
        else
        {
            pos=PxMax(pos,PxU32(c.solverIterationCounts)&255u);
            vel=PxMax(vel,PxU32(c.solverIterationCounts)>>8);
            TgsBodySim current;
            packBody(current,b,node<mRigidExternalAccelerations.mArraySize ?
                     mRigidExternalAccelerations.get(node) : PxsRigidBodyExternalAcceleration());
            // After a kinematic -> dynamic switch, hand the Direct velocity
            // to the solver on the first active step. A sleeping CPU actor
            // must keep zero velocity. Only publish() consumes this edit.
            if(const auto* v=sceneBodies.readKinematic(node))
            {
                if(v->mask&1) current.linearMass=pack(v->linear,current.linearMass.w);
                if(v->mask&2) current.angularClamp=pack(v->angular,current.angularClamp.w);
            }
            if(!sceneBodies.stage(i,current) || !sceneShapes.collect(b,node)) return false;
            // A changed/reordered slot passed full staging, not the
            // shortcut. Record its verified metadata for the next solve.
            if(bodyBlock && stableMirror)
                bodySamples[i-1]={node,SceneShapes::singleElement(b),c.solverIterationCounts,c.contactReportThreshold};
        }
    }
    if(!pos) return false;
    if(n && !seedBodies()) return false;
    TgsManifold* manifolds=reinterpret_cast<TgsManifold*>(frames+start);
    auto* routePackets=reinterpret_cast<Route*>(frames+start);
    auto* indices=reinterpret_cast<PxU32*>(reinterpret_cast<PxU8*>(frames+start)+inputManifoldBytes);
    if(indexCount) PxMemCopy(indices,laneIds[historyIndex].begin(),indexCount*sizeof(PxU32));
    auto& nextIds=laneIds[historyIndex^1];
    if(!nextIds.resize(contacts+linkCount-linkJointCount)) return false;
    for(PxU32 i=0;i<nextIds.size();i++) nextIds[i]=PX_MAX_U32;
    const PxU32 stride=modify.points?7u:pointLimit;
    if(linkCount>PX_MAX_U32/stride) return false;
    const PxU32 nl=articulations.linkCount(),linkPoints=linkCount*stride;
    TgsManifold* extended=nullptr;
    LinkContactOrigin* origins=nullptr;
    PxU32 linkPrimitives=0,linkFields=0;
    editedLinks.clear();
    if(linkCount)
    {
        const PxU64 bytes=ArticulationInertia::contactInputBytes(nl,total,linkCount,linkPoints);
        const PxU64 size=bytes+PxU64(linkCount)*sizeof(LinkContactOrigin)+anchors.indexBytes();
        if(size>limit || !reserve(LinkInput,size,true) || !linkOrder.resize(partition.capacity()) ||
           !editedLinks.reserve(PxMin(linkCount,modify.owners.size())) || (mixed && !reserve(LinkRefs,spans*4))) return false;
        for(PxU32 j=0;j<linkCount;++j)
        {
            if(linked.ids[j]>=linkOrder.size()) return false;
            linkOrder[linked.ids[j]]=j;
        }
        auto* dst=static_cast<TgsPrepBody*>(buffers[LinkInput].mapped);
        if(!mixed || !n) PxMemCopy(dst,frames,start*sizeof(TgsPrepBody));
        auto* properties=reinterpret_cast<articulation::LinkContact*>(dst+total);
        if(!articulations.mapContacts(sim,treeRanges,properties)) return false;
        extended=reinterpret_cast<TgsManifold*>(properties+nl);
        origins=reinterpret_cast<LinkContactOrigin*>(static_cast<PxU8*>(buffers[LinkInput].mapped)+bytes);
    }
    PxU32 used=0,tail=contacts,sdfFirst=gathered,laneCount=0;
    const auto& previous=history[historyIndex];
    auto& next=history[historyIndex^1];
    thresholdJobs.clear();
    thresholdLinks.clear();
    if(!next.resize(bucket.count)) return false;
    // Use only spare capacity after the live source, including the padded
    // history indices. No extra device allocation or lower capacity limit.
    // The prior eligible solve used the same offset and length, so reserve()
    // cannot have replaced Source on a hit. No other phase owns this buffer.
    // The lease covers immutable routing only. Ordinary retained slots
    // have passed the same inverse-map and shape checks. Keep motion
    // writeback and the CPU owner commit independent of route replay.
    bool saveRoutes=packed && retainedSlots && deviceContacts &&
                    (sceneBodies.deviceMotion() || (stableMirror && !reportAccelerations)) &&
                    entries<=bucket.count && bucket.count==primitives.size() && previous.size()==bucket.count &&
                    indexCount==entries && inputManifoldBytes<=buffers[Source].size-sourceBytes;
    bool replay=saveRoutes && samePartition && priorRouteOffset==sourceBytes && routeKeys.size()==bucket.count;
    // Keys and Lanes follow the registered manager order. Packets and
    // lane IDs follow the order of live patches, with no hole padding.
    // A missing partition on a touching row is never an empty row.
    const PxU32 routeEdgeLimit=PxMin(mIslandManager.getNbEdgeHandles(),graph.mFirstPartitionEdges.size());
    const auto routeIdentity=[&](PxU32 i,PxU32 ordinal,bool compare)
    {
        using F=PxcNpWorkUnitFlag;
        using Id=PxsContactManagerBase;
        const auto& out=bucket.outputs[i];
        const auto& u=bucket.managers[i]->getWorkUnit();
        const auto h=History::read(out);
        const auto& old=previous[i];
        if(firstSolver[i]!=i || primitives.slots[i]!=i || h.contact!=i+1 || old.threshold!=NoEvent ||
           (u.mNpIndex&Id::NEW_CONTACT_MANAGER_MASK) || Id::computeBucketIndexFromId(u.mNpIndex) ||
           Id::computeIndexFromId(u.mNpIndex)!=i ||
           (u.mFlags&(F::eDISABLE_RESPONSE|F::eFORCE_THRESHOLD|F::eMODIFIABLE_CONTACT|
                      F::eARTICULATION_BODY0|F::eARTICULATION_BODY1)) ||
           u.mEdgeIndex>=routeEdgeLimit || mIslandManager.getContactManager(u.mEdgeIndex)!=bucket.managers[i])
            return false;
        const auto* edge=graph.getFirstPartitionEdge(u.mEdgeIndex);
        PxU32 uid=PX_MAX_U32;
        if(out.nbPatches)
        {
            if(out.nbPatches!=1 || !out.nbContacts || ordinal>=entries || h.friction!=i+1 ||
               old.first!=ordinal || old.count!=1 || !edge || edge->mNextPatch ||
               edge->isArticulation0() || edge->isArticulation1() || edge->getEdgeIndex()!=u.mEdgeIndex ||
               edge->mUniqueIndex==PX_MAX_U32 || !partition.retains(edge,edge->mUniqueIndex,u.mNpIndex))
                return false;
            uid=edge->mUniqueIndex;
        }
        else if(out.nbContacts || h.friction || old.first || old.count || edge) return false;
        const auto current=RouteKey::make(u,uid);
        if(compare) return !std::memcmp(&routeKeys[i],&current,sizeof(current));
        routeKeys[i]=current;
        return true;
    };
    // The partition proof rejects all topology changes, including
    // deactivation, edge destruction, patch refresh and link transitions.
    // Keep an independent oracle in debug/checked builds.
#if PX_CHECKED || PX_DEBUG
    const bool expectedReplay=replay && denseRoutes;
    if(replay)
#else
    if(replay && !denseRoutes)
#endif
    {
        PxU32 ordinal=0;
        for(PxU32 i=0;i<bucket.count;++i)
        {
            if(!routeIdentity(i,ordinal,true))
            {
                replay=false;
                break;
            }
            ordinal+=PxU32(bucket.outputs[i].nbPatches!=0);
        }
        replay=replay && ordinal==entries;
    }
#if PX_CHECKED || PX_DEBUG
    if(expectedReplay && !replay)
    {
        fail("dense route invariant");
        return false;
    }
#endif
    if(replay)
    {
        // The seed required unchanged occupancy and no thresholds. Keep
        // this mapping but gather a new, validated GPU permutation below.
        used=laneCount=entries;
        PxMemCopy(next.begin(),previous.begin(),size_t(bucket.count)*sizeof(Lanes));
    }
    else
    {
        if(saveRoutes && !routeKeys.resize(bucket.count)) saveRoutes=false;
        if(bucket.count) PxMemZero(next.begin(),size_t(bucket.count)*sizeof(Lanes));
    }
    if(!replay) for(PxU32 i=0;i<bucket.count;++i)
    {
        const PxcNpWorkUnit& u=bucket.managers[i]->getWorkUnit();
        const auto& out=bucket.outputs[i];
        if(saveRoutes) saveRoutes=used==laneCount && routeIdentity(i,used,false);
        if(!out.nbPatches || (u.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE)) continue;
        if(u.mEdgeIndex>=graph.mFirstPartitionEdges.size()) return false;
        const PartitionEdge* edge=graph.getFirstPartitionEdge(u.mEdgeIndex);
        if(!edge) continue;
        const bool link=edge->isArticulation0() || edge->isArticulation1();
        const History h=History::read(out);
        if(h.friction>previous.size()) return false;
        const PxU32 first=firstSolver[i];
        const bool isMesh=first>=primitives.size();
        const bool field=first>=regularSlots();
        const bool modified=(u.mFlags&PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT)!=0;
        if(!modified && out.nbPatches>(field ? 128 : isMesh ? 4 : 1)) return false;
        // Keep the device-gathered records contiguous. Modification output
        // uses the same partition plan but owns the tail of the source.
        const PxU32 patchCount=getVulkanPatchCount(out);
        if(patchCount>nextIds.size()-laneCount) return false;
        PxU32 at=0;
        if(!link)
        {
            if(patchCount>(modified ? tail-gathered : sdfFirst-used)) return false;
            if(modified) tail-=patchCount;
            else if(field) sdfFirst-=patchCount;
            at=modified ? tail : field ? sdfFirst : used;
            if(!modified && !field) used+=patchCount;
        }
        else if(!modified) (field?linkFields:linkPrimitives)+=patchCount;
        if(saveRoutes) saveRoutes=at==laneCount && patchCount==1 && !link && !modified && !isMesh;
        next[i].first=laneCount;
        next[i].count=patchCount;
        laneCount+=patchCount;
        if(u.mFlags&PxcNpWorkUnitFlag::eFORCE_THRESHOLD)
        {
            if(link && !thresholdLinks.reserve(linkCount)) return false;
            if(!bucket.managers[i]->getShapeInteraction() ||
               (thresholdJobs.size()==thresholdJobs.capacity() &&
                !thresholdJobs.reserve(PxMax(16u,2*thresholdJobs.size())))) return false;
            // On reactivation a new manager can still own a previously
            // exceeded ShapeInteraction. Let Sc reconcile its existing flags.
            const bool prior=!h.friction || previous[h.friction-1].threshold==Above;
            thresholdJobs.pushBack({link?entries+thresholdLinks.size():at,patchCount,i,PxU32(prior)});
        }
        // RigidPartition prepends each new patch to the edge list.
        for(PxU32 k=patchCount;k;--k)
        {
            TgsManifold m={};
            const auto* patch=modified ? reinterpret_cast<const PxContactPatch*>(out.contactPatches)+k-1 : NULL;
            if(!edge || (!link && at>=contacts) ||
               !partition.route(*edge,partition.solverIndices(),partition.nodeCount(),start,n,m,patch,
                                link?treeRanges.begin():nullptr,linked.width) || m.manager!=i)
            {
                fail("manifold routing",i);
                return false;
            }
            m.firstRow=m.writeback=PX_MAX_U32;
            m.patchIndex=m.manager=first+k-1;
            if(modified)
            {
                const auto& r=modify.ranges[i];
                const PxU32 index=r.firstPoint+patch->startContactIndex;
                if(!m.count || m.count>7 || m.count+patch->startContactIndex>out.nbContacts) return false;
                m.patchIndex=m.manager=solverSlots()+r.firstPatch+k-1;
                m.firstPoint=pointLimit*gathered+index;
                m.writeback=forceSlots()+index;
            }
            else if(field)
            {
                const PxU32 slot=sdfIndices[i];
                SdfSolverRange::route(m,sdfContacts.location(slot),slot,k-1);
            }
            else if(isMesh)
            {
                m.count=out.nbPatches;
                const bool plane=u.getGeomType0()==PxGeometryType::ePLANE || u.getGeomType1()==PxGeometryType::ePLANE;
                m.firstPoint=out.nbContacts-(ll.getCreateAveragePoint() && !plane ? out.nbPatches : 0);
                // Before device gather this is a count, not a point offset.
                // Vertex-plane reports have no triangle face-index stream.
                if(plane) m.firstPoint|=0x80000000u;
            }
            if(h.friction)
            {
                const auto& old=previous[h.friction-1];
                if(old.first>indexCount || old.count>indexCount-old.first) return false;
                m.firstPrevious=old.first;
                m.previousCount=old.count;
            }
            if(link)
            {
                const PxU32 id=edge->mUniqueIndex;
                if(id>=linkOrder.size() || partition.patchIndex(id)!=k-1) return false;
                const PxU32 lane=linkOrder[id];
                if(lane>=linkCount || linked.ids[lane]!=id) return false;
                nextIds[next[i].first+k-1]=lane;
                if(u.mFlags&PxcNpWorkUnitFlag::eFORCE_THRESHOLD)
                {
                    const PxU64 baseInput=PxU64(total)*sizeof(TgsPrepBody)+PxU64(nl)*sizeof(articulation::LinkContact);
                    thresholdLinks.pushBack({baseInput+PxU64(lane)*sizeof(TgsManifold),
                        (PxU64(entries)+thresholdLinks.size())*sizeof(TgsManifold),sizeof(TgsManifold)});
                }
                if(modified)
                {
                    const PxU64 src=PxU64(total)*sizeof(TgsPrepBody)+PxU64(entries)*sizeof(TgsManifold);
                    const PxU64 dst=PxU64(total)*sizeof(TgsPrepBody)+PxU64(nl)*sizeof(articulation::LinkContact)+
                                    PxU64(linkCount)*sizeof(TgsManifold);
                    editedLinks.pushBack({src+PxU64(m.firstPoint)*sizeof(TgsPoint),
                                         dst+PxU64(lane)*stride*sizeof(TgsPoint),PxU64(m.count)*sizeof(TgsPoint)});
                    m.firstPoint=lane*stride;
                }
                origins[lane]={modified?LinkContactOrigin::Provided:field?LinkContactOrigin::Sdf:LinkContactOrigin::Primitive,m};
                extended[lane]=m;
            }
            else if(packed)
            {
                // Unmodified routes have a single binary dominance per body.
                // Keep the flags word intact for validation and future bits.
                const PxU32 dominance=PxU32(m.scales.x!=0)|(PxU32(m.scales.z!=0)<<1);
                routePackets[at++]={m.bodyA,m.bodyB,m.partition,m.flags,m.entry,m.firstPrevious,
                                    m.previousCount,m.manager,m.material.x,m.torsionRadius,m.minRadius,dominance};
            }
            else manifolds[at++]=m;
            edge=edge->mNextPatch;
        }
        if(edge) return false;
    }
    if(used!=sdfFirst || tail!=gathered || laneCount!=nextIds.size()) { fail("incomplete contact list",laneCount); return false; }
    const PxU32 jobs=thresholdJobs.size();
    const PxU32 zeroCount=modify.zeroThresholds.size();
    if((jobs || zeroCount) && !getForceChangedThresholdStream().reserve(jobs+zeroCount)) return false;
    // Extended patches are in solve order and a single manager can
    // straddle partitions. Project them into contiguous job ranges on
    // the GPU. Use a distinct key per link, including self collisions.
    const bool compact=!thresholdLinks.empty();
    if(compact)
    {
        const PxU64 slotBytes=(PxU64(total)+nl)*sizeof(TgsBodySlot);
        const PxU64 manifoldBytes=(PxU64(entries)+thresholdLinks.size())*sizeof(TgsManifold);
        if(slotBytes>limit || manifoldBytes>limit || !reserve(ThresholdSlots,slotBytes,true) ||
           !reserve(ThresholdSource,manifoldBytes)) return false;
        auto* keys=static_cast<TgsBodySlot*>(buffers[ThresholdSlots].mapped);
        PxMemZero(keys,size_t(slotBytes));
        for(PxU32 i=0;i<total;++i) keys[i].reportThreshold=slots[i].reportThreshold;
        articulations.thresholdSlots(keys+total);
        for(PxU32 i=0;i<total+nl;++i) keys[i].node=i?i:PX_MAX_U32;
    }
    const ThresholdStream limits={compact?buffers[ThresholdSlots]:sceneBodies.scene(),buffers[compact?ThresholdSource:Source],
        buffers[Cache],buffers[ThresholdWork],buffers[ThresholdPacket],compact?0u:capacity,compact?total+nl:total,
        entries+thresholdLinks.size(),bucket.count,jobs,forceCount,forceOffset,mDt,compact};
    if(jobs)
    {
        if(!thresholdsReady) thresholdsReady=thresholds.init();
        if(!thresholdsReady || !reserve(ThresholdWork,limits.scratchBytes(jobs)) ||
           !reserve(ThresholdPacket,limits.packetBytes(jobs),true)) return false;
        PxMemCopy(limits.packet.mapped,thresholdJobs.begin(),sizeof(ThresholdJob)*jobs);
    }
    Dy::BiasCoefficientCollection bias;
    bias.set(true,!pgs,pos);
    const float step=pgs ? mDt : mDt/float(pos);
    JointStream jointStream={buffers[JointInput],buffers[Source],jointCount,0,mDt,1.f/step,getLengthScale(),bias.joint};
    if(jointCount)
    {
        PxU32 units=0;
        auto allocate=[&](PxU64 bytes,PxU64 preserve)->void* {
            if(bytes>np.ctx.properties.limits.maxStorageBufferRange || !reserve(JointInput,bytes,true,preserve))
                return nullptr;
            return buffers[JointInput].mapped;
        };
        if(!joints.prepare(mIslandManager,partition,start,n,manifolds+contacts,allocate,
                           getConstraintWriteBackPool().size(),jointStream.rows,units,jointStream.d6,d6Reader.owners()) ||
           units>PX_MAX_U32-stream.rows)
        {
            fail("joint preparation",jointCount);
            return false;
        }
        stream.rows+=units;
        stream.joints=true;
        stream.jointInput=&jointStream;
        stream.reportJoints=jointCount;
        // Match PxgTGSCudaSolverCore::solvePartitions for rigid islands.
        stream.wholeIsland=!pgs && !sim.getNbActiveNodes(IG::Node::eARTICULATION_TYPE) && PxU64(total)*p.slabs<=944;
    }
    JointStream linkStream={buffers[LinkJointInput],buffers[LinkInput],linkJointCount,0,mDt,1.f/step,getLengthScale(),bias.joint};
    auto* linkRecords=linkJointCount?reinterpret_cast<PxU32*>(reinterpret_cast<TgsPoint*>(extended+linkCount)+linkPoints):nullptr;
    if(linkJointCount)
    {
        PxU32 units=0;
        const auto allocate=[&](PxU64 bytes,PxU64 preserve)->void* {
            if(bytes>limit || !reserve(LinkJointInput,bytes,true,preserve)) return nullptr;
            return buffers[LinkJointInput].mapped;
        };
        if(!linkJoints.prepare(mIslandManager,partition,start,n,extended,allocate,getConstraintWriteBackPool().size(),
                               linkStream.rows,units,linkStream.d6,d6Reader.owners(),&linked,treeRanges.begin())) return false;
        for(PxU32 lane:linked.jointLanes)
        {
            extended[lane].firstPoint=lane*stride;
            origins[lane]={LinkContactOrigin::Provided,extended[lane]};
            // Invalidate the report cookie before submitting this frame.
            linkRecords[lane*(sizeof(TgsFrictionCache)/4)+7]=0;
        }
    }
    if(entries && !reserve(Rows,PxU64(patches)*sizeof(TgsContactPatch)+PxU64(stream.rows)*sizeof(TgsContactRow)))
        return false;
    const PrimitiveRange range={buffers[meshes.size() ? Reports : Contacts],buffers[DeviceChanges],regularSlots(),
        0,used,0,true,0,pointLimit,meshes.size(),ll.getCreateAveragePoint(),packed,saveRoutes};
    const SdfSolverRange fields={sdfContacts.stream,sdfContacts.patches(),sdfContacts.points(),sdfFirst,
        gathered-sdfFirst,pointLimit*sdfFirst,pointLimit*regularSlots()};
    const PrepStream prep={buffers[Source],buffers[Cache],pointCount,indexCount,0,previousPatches,previousPatches+linkCount,
        forceCount,solverCount,mDt,1.f/step,getBounceThreshold(),getFrictionOffsetThreshold(),getCorrelationDistance(),
        bias.rigidContact,&plan,used ? &range : NULL,getCCDSeparationThreshold(),fields.count ? &fields : nullptr};
    const ContactStream* cs=entries ? &stream : NULL;
    const PrepStream* raw=entries ? &prep : NULL;
    const PrimitiveRange linkRange={range.contacts,range.status,range.managers,0,linkPrimitives,0,true,0,
                                    pointLimit,meshes.size(),range.paddedMeshes};
    const SdfSolverRange linkSdf={fields.contacts,fields.patches,fields.points,0,linkFields,0,fields.forceBase};
    const LinkContactReports linkReports={linkPrimitives?&linkRange:nullptr,linkFields?&linkSdf:nullptr,forceCount};
    const bool gatherLinks=linkPrimitives || linkFields;
    if(linkCount && indexCount)
        PxMemCopy(origins+(gatherLinks?linkCount:0),indices,indexCount*sizeof(PxU32));
    const ArticulationInertia::RigidPool pool={buffers[Velocities],buffers[LinkRefs],p,linked.ends.begin(),
                                              linked.ends.size(),32/linked.width,n!=0,true};
    ArticulationInertia::ContactSetup ext={buffers[LinkInput],total,linkCount,linkPoints,getBounceThreshold(),
        bias.rigidContact,nullptr,mixed?&buffers[Active]:nullptr,mixed?p.slabs:0,mixed?&pool:nullptr,
        linked.staticCount,linked.selfCount,stride,gatherLinks?&linkReports:nullptr,&anchors,linkJointCount?&linkStream:nullptr};
    if(!articulations.configure(linkCount?&ext:nullptr)) { fail("link configuration",linkCount); return false; }
    const PxU64 statusBytes=TgsBodies::statusBytes(p,cs,raw);
    // Atomic claims, routing scans and validation scratch never need to
    // cross the host bus. Read back the error word, routes and joint reports.
    const PxU64 routeBytes=PxU64(patches)*12;
    const PxU64 jointBytes=PxU64(jointCount)*8*sizeof(PxU32);
    if(!reserve(Status,mixed?PxMax(statusBytes,TgsBodies::mixedBytes(p)):statusBytes) ||
       !reserve(StatusReadback,4+routeBytes+jointBytes,true) || !solver.begin()) return false;
    makeVisible(solver.cmd);
    const VkDeviceSize manifoldStart=PxU64(total)*sizeof(TgsPrepBody);
    VkBufferCopy uploads[3]={{0,0,fixedBytes}};
    PxU32 uploadCount=1;
    if(inputManifoldBytes && !replay)
        uploads[uploadCount++]={fixedBytes,saveRoutes ? sourceBytes : manifoldStart+(packed?manifoldBytesFull:0),inputManifoldBytes};
    if(laneBytes) uploads[uploadCount++]={fixedBytes+inputManifoldBytes,
        manifoldStart+manifoldBytesFull+PxU64(pointCount)*sizeof(TgsPoint),laneBytes};
    vkCmdCopyBuffer(solver.cmd,buffers[SourceUpload].handle,buffers[Source].handle,uploadCount,uploads);
    if(n && !sceneBodies.upload(solver.cmd,frame.retainedMap)) return false;
    vkCmdFillBuffer(solver.cmd,buffers[Active].handle,0,VK_WHOLE_SIZE,0);
    if(!entries) vkCmdFillBuffer(solver.cmd,buffers[Refs].handle,0,VK_WHOLE_SIZE,PX_MAX_U32);
    if(solving)
    {
        if(previousPatches)
        {
            const VkBufferCopy copy={PxU64(previousBase)*sizeof(TgsFrictionCache),0,
                                     PxU64(previousPatches)*sizeof(TgsFrictionCache)};
            vkCmdCopyBuffer(solver.cmd,buffers[OldCache].handle,buffers[Cache].handle,1,&copy);
        }
        if(forceBytes) vkCmdFillBuffer(solver.cmd,buffers[Cache].handle,forceOffset,forceBytes,0);
        modify.gather(solver.cmd,buffers[Source],PxU64(total)*sizeof(TgsPrepBody)+
                      PxU64(entries)*sizeof(TgsManifold)+PxU64(gathered)*pointLimit*sizeof(TgsPoint));
    }
    if(!editedLinks.empty())
    {
        makeVisible(solver.cmd);
        vkCmdCopyBuffer(solver.cmd,buffers[Source].handle,buffers[LinkInput].handle,editedLinks.size(),editedLinks.begin());
    }
    makeVisible(solver.cmd);
    if(!articulations.recordBegin(solver.cmd)) return false;
    if(n)
    {
        if(!solver.initialize(p,buffers[Velocities],buffers[Refs],buffers[Active],buffers[Bodies],buffers[Status],
                              pack(mGravity,step),mInvDt,cs,raw,&frame,mixed?articulations.iterations()->pass:nullptr,mixed)) return false;
        SceneParticles* shared=particles.mixed?&particles:nullptr;
        if(shared && !shared->beginFem(solver,buffers[ParticleLeaves],buffers[Status],buffers[StatusReadback],mGravity,mDt,!pgs,
                                      substeps,capacity,total,nullptr,trees?&articulations:nullptr)) return false;
        if(surfaces.hasDynamics())
        {
            SceneVolumes* mixedVolumes=volumes.hasFrame()?&volumes:nullptr;
            if(mixedVolumes && !mixedVolumes->collect(mIslandManager,ll,sdf)) return false;
            if(!surfaces.couple(solver,pos,vel,substeps,mixedVolumes,shared,false,trees?&articulations:nullptr)) return false;
        }
        else if(volumes.hasDynamics())
        {
            if(!volumes.collect(mIslandManager,ll,sdf) || !volumes.couple(solver,pos,vel,substeps,shared,false,trees?&articulations:nullptr)) return false;
        }
        else if(particles.contacts)
        {
            if(!particles.couple(solver,buffers[ParticleLeaves],buffers[Status],mGravity,mDt,!pgs,substeps,
                                 capacity,total,articulations,nullptr,frictionEveryIteration)) return false;
        }
        else if(!solver.solveContactIsland(pos,vel,substeps,articulations.iterations(),nullptr,true)) return false;
    }
    else if(trees && (surfaces.hasDynamics() || volumes.hasDynamics()))
    {
        vkCmdFillBuffer(solver.cmd,buffers[Status].handle,0,4,0);
        SceneParticles* shared=particles.mixed?&particles:nullptr;
        if(shared && !shared->beginFem(solver,buffers[ParticleLeaves],buffers[Status],buffers[StatusReadback],mGravity,mDt,!pgs,
                                      substeps,capacity,total,&sim,&articulations)) return false;
        SceneVolumes* mixedVolumes=volumes.hasFrame()?&volumes:nullptr;
        if(mixedVolumes && !mixedVolumes->collect(mIslandManager,ll,sdf)) return false;
        if(surfaces.hasDynamics())
        {
            if(!surfaces.couple(solver,pos,vel,substeps,mixedVolumes,shared,false,&articulations,
                                &buffers[Status],capacity,frictionEveryIteration)) return false;
        }
        else if(!volumes.couple(solver,pos,vel,substeps,shared,false,&articulations,&buffers[Status],
                                capacity,frictionEveryIteration)) return false;
    }
    else if(particles.hasLinks)
    {
        // There is no TgsFrame in a scene with only links and prescribed bodies.
        vkCmdFillBuffer(solver.cmd,buffers[Status].handle,0,4,0);
        if(!particles.couple(solver,buffers[ParticleLeaves],buffers[Status],mGravity,mDt,!pgs,substeps,
                             capacity,total,articulations,&sim,frictionEveryIteration)) return false;
    }
    else if(!articulations.recordStandalone(solver.cmd,pos,vel,frictionEveryIteration)) return false;
    if(!articulations.recordEnd(solver.cmd)) return false;
    if(particles.hasLinks && !particles.publishLinks(solver.cmd)) return false;
    if(solving && forceBytes)
    {
        makeVisible(solver.cmd);
        if(compact)
        {
            if(entries)
            {
                const VkBufferCopy copy={PxU64(total)*sizeof(TgsPrepBody),0,PxU64(entries)*sizeof(TgsManifold)};
                vkCmdCopyBuffer(solver.cmd,buffers[Source].handle,limits.source.handle,1,&copy);
            }
            vkCmdCopyBuffer(solver.cmd,buffers[LinkInput].handle,limits.source.handle,thresholdLinks.size(),thresholdLinks.begin());
        }
        if(jobs && !thresholds.record(solver.cmd,limits)) return false;
        modify.scatter(solver.cmd,buffers[Cache],forceOffset+PxU64(forceSlots())*4);
        if(!meshes.size())
        {
            if(!deviceContacts)
            {
                const VkBufferCopy copy={forceOffset,0,forceBytes};
                vkCmdCopyBuffer(solver.cmd,buffers[Cache].handle,buffers[Impulses].handle,1,&copy);
            }
        }
        else
        {
            // Avoid one host copy region per manager. The SDK consumes
            // mesh impulses directly in the force/face part of SphereReport.
            const PxU64 prefix=PxU64(primitives.size())*pointLimit*4;
            const PxU64 friction=PxU64(forceCount)*4;
            const VkBufferCopy copies[]={{forceOffset+friction,friction,forceBytes-friction},{forceOffset,0,prefix}};
            vkCmdCopyBuffer(solver.cmd,buffers[Cache].handle,buffers[Impulses].handle,prefix ? 2u : 1u,copies);
            if(sdfContacts.points())
            {
                const PxU64 offset=PxU64(pointLimit)*regularSlots()*4;
                const VkBufferCopy sdfCopy={forceOffset+offset,offset,PxU64(sdfContacts.points())*4};
                vkCmdCopyBuffer(solver.cmd,buffers[Cache].handle,buffers[Impulses].handle,1,&sdfCopy);
            }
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
    if(n)
    {
        sceneBodies.download(solver.cmd,mDt);
        if(!sceneShapes.record(solver.cmd,frame.scene,capacity,start,total,VK_NULL_HANDLE,retainedIds)) return false;
    }
    else if(!sceneShapes.record(solver.cmd,articulations.state(),0,0,0)) return false;
    // A standalone tree uses its own validation storage.
    if(n || particles.hasLinks || surfaces.hasDynamics() || volumes.hasDynamics() || jointBytes || (entries && routeBytes))
    {
        makeVisible(solver.cmd);
        VkBufferCopy results[3]={{0,0,4}};
        PxU32 resultCount=1;
        if(entries && routeBytes) results[resultCount++]={TgsBodies::rowCountOffset(p,stream,prep)+4,4,routeBytes};
        if(jointBytes) results[resultCount++]={PxU64(stream.reportBase(p))*4,4+routeBytes,jointBytes};
        vkCmdCopyBuffer(solver.cmd,buffers[Status].handle,buffers[StatusReadback].handle,resultCount,results);
    }
    const bool submitted=solver.finish();
    if(particles.inFlight && !particles.mixed)
    {
        PxU32 error=0;
        if(!particles.complete(submitted,buffers[ParticleLeaves],error)) { fail("coupled particle solve",error); return false; }
    }
    if(!submitted) return false;
    const PxU32* status=static_cast<PxU32*>(buffers[StatusReadback].mapped);
    if(n && *status) { fail("rigid device validation",*status); return false; }
    if(!articulations.validate()) { fail("articulation",articulations.status()); return false; }
    for(PxU32 lane:linked.jointLanes)
        if(!SceneJoints::valid(linkRecords+lane*(sizeof(TgsFrictionCache)/4),0,lane)) return false;
    if(surfaces.pending())
    {
        PxU32 error=0;
        if(!surfaces.run(error))
        {
            // These staged slots were overwritten by a completed GPU frame
            // that cannot be published. Force full uploads after recovery.
            if(n) sceneBodies.reject();
            if(error==SceneSurfaces::ContactOverflow) { femOverflow=true; return true; }
            fail("coupled surface solve",error);
            return false;
        }
        surfaceCompleted=true;
    }
    if(volumes.pending())
    {
        PxU32 error=0;
        if(!volumes.run(error))
        {
            if(recoverVolumeOverflow())
            {
                if(n) sceneBodies.reject();
                return true;
            }
            fail("coupled volume solve",error);
            return false;
        }
        volumeCompleted=true;
    }
    if(const PxU32 error=sceneShapes.publish()) { fail("integrated shape validation",error); return false; }
    // The device assigns padded lane IDs. Keep the cache itself on device,
    // and use the returned permutation for next frame's history references.

    if(entries)
    {
        const PxU32* routes=status+1;
        const PxU32* jointRecords=status+1+routeBytes/4;
        PxU32 routed=0,jointReports=0;
        for(PxU32 lane=0;lane<patches;++lane)
        {
            const PxU32 index=routes[3*lane];
            if(!index) continue;
            if(index>entries) return false;
            if(replay)
            {
                // The exact bijection was checked on this frame. The GPU
                // may return a different lane order, including padding.
                auto& id=nextIds[index-1];
                if(id!=PX_MAX_U32) return false;
                id=lane;
                ++routed;
                continue;
            }
            if(index>contacts)
            {
                if(!SceneJoints::valid(jointRecords,index-1-contacts,lane)) return false;
                ++jointReports;
                continue;
            }
            const PxU32 manager=packed?routePackets[index-1].manager:manifolds[index-1].patchIndex;
            if(manager>=solverCount) return false;
            const PxU32 nprim=primitives.size();
            const bool modified=manager>=solverSlots();
            const PxU32 owner=modified ? modify.owners[manager-solverSlots()] :
                manager<nprim ? primitives.slots[manager] :
                manager<regularSlots() ? meshes.slots[(manager-nprim)/4] : packed ? PX_MAX_U32 : manifolds[index-1].outB;
            if(owner>=bucket.count) return false;
            const PxU32 first=modified ? solverSlots()+modify.ranges[owner].firstPatch : firstSolver[owner];
            if(manager<first || manager-first>=next[owner].count) return false;
            auto& id=nextIds[next[owner].first+manager-first];
            if(id!=PX_MAX_U32) return false;
            id=linkCount+lane;
            ++routed;
        }
        if(routed!=contacts || jointReports!=jointCount) return false;
    }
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
               next[record.manager].threshold!=NoEvent || !next[record.manager].count) return false;
            auto* cm=bucket.managers[record.manager];
            if(!(cm->getWorkUnit().mFlags&PxcNpWorkUnitFlag::eFORCE_THRESHOLD)) return false;
            next[record.manager].threshold=record.exceeded ? Above : Below;
        }
        if(!changes.resize(header.count)) return false;
        for(PxU32 j=0;j<header.count;j++)
        {
            const auto& record=records[j];
            auto* cm=bucket.managers[record.manager];
            const PxU32 id=cm->getWorkUnit().mEdgeIndex;
            PxNodeIndex a=sim.mCpuData.getNodeIndex1(id),b=sim.mCpuData.getNodeIndex2(id);
            PxOrder(a,b);
            changes[j]={cm->getShapeInteraction(),record.impulse,record.limit,a,b,record.total,0};
        }
    }
    if(solving)
    {
        PxSwap(buffers[OldCache],buffers[Cache]);
        // reportOffset is 16-byte aligned. reserve(Cache,...) already
        // checked the whole writeback against maxStorageBufferRange.
        if(deviceContacts && forceBytes) deviceForceWord=PxU32(forceOffset/4);
    }
    if(zeroCount)
    {
        auto& changes=getForceChangedThresholdStream();
        const PxU32 first=changes.size();
        if(!changes.resize(first+zeroCount)) return false;
        for(PxU32 j=0;j<zeroCount;j++)
        {
            const auto* cm=bucket.managers[modify.zeroThresholds[j]];
            const PxU32 edge=cm->getWorkUnit().mEdgeIndex;
            PxNodeIndex a=sim.mCpuData.getNodeIndex1(edge),b=sim.mCpuData.getNodeIndex2(edge);
            PxOrder(a,b);
            changes[first+j]={cm->getShapeInteraction(),0.f,0.f,a,b,0.f,0};
        }
    }
    if(!replay) for(PxU32 i=0;i<bucket.count;++i)
    {
        auto& out=bucket.outputs[i];
        History{History::read(out).contact,next[i].count ? i+1 : 0}.write(out);
    }
    historyIndex^=1;
    if(linkJointCount) linkJoints.publish(linkRecords,getConstraintWriteBackPool().begin(),&linked.jointLanes);
    if(jointCount) joints.publish(status+1+routeBytes/4,getConstraintWriteBackPool().begin());
    if(linkStream.d6) d6Reader.publish(linkStream,PxU64(linkRecords-static_cast<PxU32*>(buffers[LinkInput].mapped)),mInvDt,linkCount);
    if(jointStream.d6) d6Reader.publish(jointStream,stream.reportBase(p),mInvDt);
    previousBase=previousPatches;
    previousPatches=patches+linkCount;
    articulations.publish();
    // Only after solver, shape, contact and joint validation succeeded.
    // Direct motion has no host result to merge. For ordinary scenes the
    // packet and slot list stay pinned until all distinct owners commit.
    if(retainedSlots && sceneBodies.deviceMotion()) sceneBodies.finishRanges();
    else if(n && bodyBlock && !sceneBodies.deviceMotion()) commitPending=true;
    else if(n) sceneBodies.publish([&](PxU32 i,PxU32 node,const TgsBodySim& body) {
        prefetchBody(sim,slots,i,total,false);
        commitBody(bodyAt(sim,node),body);
    });
    if(saveRoutes)
    {
        publishedRouteOffset=sourceBytes;
        routeProof=RouteProof::Seed;
    }
    if(retainedSlots) sceneShapes.bindSlots();
    singleShapeRows=allSingle;
    reportsReady=n && reportAccelerations;
    return true;
}
}

bool scheduleRigidUpdate(Dy::Context& dynamics,PxLightCpuTask& postPartitioning,PxBaseTask& postSolver,float dt,const PxVec3& gravity)
{
    return static_cast<SceneDynamics&>(dynamics).schedule(postPartitioning,postSolver,dt,gravity);
}

DirectShapeRows directShapeRows(const Dy::Context& dynamics,PxU32 count)
{
    return static_cast<const SceneDynamics&>(dynamics).directRows(count);
}

void invalidateShape(Dy::Context& dynamics,PxU32 id)
{
    static_cast<SceneDynamics&>(dynamics).invalidate(id);
}

void invalidatePrimitiveOrder(Dy::Context& dynamics)
{
    static_cast<SceneDynamics&>(dynamics).invalidatePrimitiveOrder();
}

bool editedShape(Dy::Context& dynamics,const Sc::BodySim& body)
{
    return static_cast<SceneDynamics&>(dynamics).editedShape(body);
}

void updateContactDistances(Dy::Context& dynamics,Sc::Scene& scene,const PxBitMap& rigid,const PxBitMap& links,float dt)
{
    static_cast<SceneDynamics&>(dynamics).distances(scene,rigid,links,dt);
}

const RigidShapeResult* integratedShape(const Dy::Context& dynamics,PxU32 id)
{
    return static_cast<const SceneDynamics&>(dynamics).integrated(id);
}

void dynamicsDemand(const Dy::Context& dynamics,PxGpuDynamicsMemoryConfigStatistics& stats)
{
    const auto& scene=static_cast<const SceneDynamics&>(dynamics);
    stats.rigidContactCount=scene.peakPoints;
    stats.rigidPatchCount=scene.peakPatches;
    stats.particleContacts=scene.particles.peakContacts;
    stats.deformableSurfaceContacts=scene.surfaces.peakContacts;
    stats.deformableVolumeContacts=stats.softbodyContacts=scene.volumes.contactPeak();
}

bool prepareRigidAccelerations(Dy::Context& dynamics,PxsExternalAccelerationProvider& rows,PxU32 count)
{
    return static_cast<SceneDynamics&>(dynamics).prepareRigidAccelerations(rows,count);
}

bool dynamicsFailed(const Dy::Context& dynamics)
{
    return static_cast<const SceneDynamics&>(dynamics).failed();
}

PxVulkanContext& dynamicsDevice(Dy::Context& dynamics)
{
    return static_cast<SceneDynamics&>(dynamics).deviceContext();
}

PxU32 shapeIndex(const Dy::Context& dynamics,const PxsShapeCore& shape)
{
    return static_cast<const SceneDynamics&>(dynamics).indexOf(shape);
}

bool evaluateSDF(Dy::Context& dynamics,PxVulkanContext& context,const PxVulkanSDFQuery& request)
{
    return static_cast<SceneDynamics&>(dynamics).querySDF(context,request);
}

bool readContacts(Dy::Context& dynamics,PxVulkanContext& context,const PxVulkanContactRead& request)
{
    return static_cast<SceneDynamics&>(dynamics).getContacts(context,request);
}

bool readScene(Dy::Context& dynamics,const NpScene& scene,PxVulkanContext& context,const PxVulkanRigidRead& rigid,
               SceneReadBatch& batch)
{
    auto& state=static_cast<SceneDynamics&>(dynamics);
    return state.read(scene,context,rigid,&batch) &&
           (!batch.contacts || state.readContactBatch(context,*batch.contacts,batch));
}

bool captureParticles(Dy::Context& dynamics,NpScene& scene,PxPBDParticleSystem* const* systems,PxU32 count,bool rigid,float dt)
{
    auto& d=static_cast<SceneDynamics&>(dynamics);
    if(!d.particles.capture(scene,systems,count,rigid)) return false;
    if(!d.surfaces.active() && !d.volumes.hasFrame()) d.particles.mixed=false;
    return d.predictParticles(dt,scene.getScScene().getGravity());
}

bool femCapacityExceeded(Dy::Context& dynamics)
{
    return static_cast<SceneDynamics&>(dynamics).femOverflow;
}
void saveFemKinematics(Dy::Context& dynamics,Sc::BodyCore* const* bodies,PxU32 count)
{
    static_cast<SceneDynamics&>(dynamics).saveFemKinematics(bodies,count);
}
bool beginFemLoads(Dy::Context& dynamics,Sc::ArticulationSim* const* trees,PxU32 count)
{
    auto& d=static_cast<SceneDynamics&>(dynamics);
    if(!d.surfaces.active() && !d.volumes.hasFrame()) return false;
    for(PxU32 t=0;t<count;t++)
        for(PxU32 i=0;i<trees[t]->getNbBodies();i++) d.saveLoad(*trees[t]->getBodies()[i]);
    return true;
}
void saveFemRigidLoads(Dy::Context& dynamics,PxsRigidBody* const* bodies,PxU32 count)
{
    // Reuse the already gathered active, modified bodies. No additional
    // island scan or node-indexed allocation is needed.
    auto& d=static_cast<SceneDynamics&>(dynamics);
    for(PxU32 i=0;i<count;i++)
        d.saveLoad(*Sc::BodyCore::getCore(bodies[i]->getCore()).getSim());
}
void finishFemLoads(Dy::Context& dynamics)
{
    auto& d=static_cast<SceneDynamics&>(dynamics);
    if(d.femOverflow)
    {
        for(const auto& saved:d.pendingLoads)
        {
            auto& body=*saved.body;
            // Without acceleration reports SDK forces can modify CPU
            // velocity before upload. Direct loads use a separate buffer.
            auto& core=body.getBodyCore().getCore();
            core.linearVelocity=saved.linear;
            core.angularVelocity=saved.angular;
            // Preserve original units: a retry may have a different dt.
            if(saved.acceleration) body.setSpatialAcceleration(&saved.linearPerSec,&saved.angularPerSec);
            if(saved.impulse) body.addSpatialVelocity(&saved.linearPerStep,&saved.angularPerStep);
            if(saved.direct) body.raiseInternalFlag(Sc::ActorSim::BF_VULKAN_ACCELERATION);
        }
    }
    d.pendingLoads.clear();
}
bool captureSurface(Dy::Context& dynamics,NpScene& scene,NpDeformableSurface& actor,float dt,bool dynamicBodies)
{
    auto& d=static_cast<SceneDynamics&>(dynamics);
    return d.surfaces.capture(scene,actor,d.getSolverType()==PxSolverType::eTGS,dt,dynamicBodies);
}
void removeSurface(Dy::Context& dynamics,NpDeformableSurface& actor)
{
    static_cast<SceneDynamics&>(dynamics).surfaces.remove(actor);
}

bool captureVolume(Dy::Context& dynamics,NpScene& scene,PxDeformableVolume* const* actors,PxU32 count,float dt)
{
    auto& d=static_cast<SceneDynamics&>(dynamics);
    return d.volumes.capture(scene,actors,count,d.getSolverType()==PxSolverType::eTGS,
        scene.getFlags().isSet(PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS),dt);
}

void removeVolume(Dy::Context& dynamics,NpDeformableVolume& actor)
{
    static_cast<SceneDynamics&>(dynamics).volumes.remove(actor);
}

void cancelParticles(Dy::Context& dynamics)
{
    static_cast<SceneDynamics&>(dynamics).particles.cancel();
}

void removeParticleVolume(Dy::Context& dynamics,PxPBDParticleSystem& user)
{
    cancelParticles(dynamics);
    detachVolume(user);
}

void trackArticulation(Dy::Context& dynamics,Sc::ArticulationSim& tree,bool added)
{
    static_cast<SceneDynamics&>(dynamics).trackTree(tree,added);
}

const PxArticulationGPUAPIMaxCounts& articulationMaxCounts(Dy::Context& dynamics)
{
    return static_cast<SceneDynamics&>(dynamics).treeLimits();
}

bool updateArticulations(Dy::Context& dynamics,NpScene& scene,PxVulkanContext* context,const PxVulkanArticulationCompute* request)
{
    return static_cast<SceneDynamics&>(dynamics).updateTrees(scene,context,request,false);
}

bool enqueueArticulationCompute(Dy::Context& dynamics,NpScene& scene,PxVulkanContext& context,
                                const PxVulkanArticulationCompute& request,bool propagate)
{
    return static_cast<SceneDynamics&>(dynamics).updateTrees(scene,&context,&request,true,propagate);
}

bool writeArticulations(Dy::Context& dynamics,PxVulkanContext& context,const PxVulkanArticulationWrite& request,
                        float wake,bool asynchronous)
{
    return static_cast<SceneDynamics&>(dynamics).setTrees(context,request,wake,asynchronous);
}

bool readArticulations(Dy::Context& dynamics,PxVulkanContext& context,const PxVulkanArticulationRead& request)
{
    return static_cast<SceneDynamics&>(dynamics).getTrees(context,request);
}

bool readD6(Dy::Context& dynamics,PxVulkanContext& context,const PxVulkanD6Read& request)
{
    return static_cast<SceneDynamics&>(dynamics).getD6(context,request);
}

void setD6Owner(Dy::Context& dynamics,PxU32 id,bool live)
{
    static_cast<SceneDynamics&>(dynamics).setD6(id,live);
}

bool readDynamics(Dy::Context& dynamics,const NpScene& scene,PxVulkanContext& context,const PxVulkanRigidRead& request)
{
    return static_cast<SceneDynamics&>(dynamics).read(scene,context,request);
}

void retireBody(Dy::Context& dynamics,PxU32 node)
{
    static_cast<SceneDynamics&>(dynamics).retire(node);
}

void invalidateDirectVelocity(Dy::Context& dynamics,Sc::BodySim& body,PxU32 mask,bool reset)
{
    static_cast<SceneDynamics&>(dynamics).invalidateDirectVelocity(body,mask,reset);
}

void queueDirectTarget(Dy::Context& dynamics,PxU32 node)
{
    static_cast<SceneDynamics&>(dynamics).queueDirectTarget(node);
}

void preserveDirectMass(Dy::Context& dynamics,const Sc::BodySim& body)
{
    static_cast<SceneDynamics&>(dynamics).preserveDirectMass(body);
}

void preserveDirectMassFrame(Dy::Context& dynamics,const Sc::BodySim& body,PxQuat& actor)
{
    static_cast<SceneDynamics&>(dynamics).preserveDirectMassFrame(body,actor);
}

void preserveDirectJointFrame(Dy::Context& dynamics,const Sc::BodySim& body,const Dy::ArticulationJointCore& joint)
{
    static_cast<SceneDynamics&>(dynamics).preserveDirectJointFrame(body,joint);
}

void setDirectActorRotation(Dy::Context& dynamics,PxU32 node,const PxQuat& actor)
{
    static_cast<SceneDynamics&>(dynamics).setDirectActorRotation(node,actor);
}

void invalidateBodySamples(Dy::Context& dynamics)
{
    static_cast<SceneDynamics&>(dynamics).invalidateBodySamples();
}

void registerBody(Dy::Context& dynamics,PxU32 node)
{
    static_cast<SceneDynamics&>(dynamics).registerBody(node);
}

bool writeDynamics(Dy::Context& dynamics,NpScene& scene,PxVulkanContext& context,const PxVulkanRigidWrite& request,bool asynchronous)
{
    return static_cast<SceneDynamics&>(dynamics).write(scene,context,request,asynchronous);
}

void readBodyAcceleration(const Dy::Context& dynamics,PxU32 node,PxU32& lastNode,PxVec3& linear,PxVec3& angular)
{
    static_cast<const SceneDynamics&>(dynamics).readAcceleration(node,lastNode,linear,angular);
}

Dy::Context* createSceneDynamics(PxsContext& ll,PxvNphaseImplementationFallback& registry,
                                IG::SimpleIslandManager& islands,Cm::VirtualAllocatorCallback& allocator,
                                Bp::BroadPhase* bp,PxVulkanContext* solverDevice,const Bp::BoundsArray& bounds,const PxSceneDesc& desc,PxU64 id)
{
    SceneDynamics* scene=PX_NEW(SceneDynamics)(ll,islands,allocator,bp,solverDevice,bounds,desc,id);
    static_cast<PxsNphaseImplementationContext&>(registry).mBatch=scene;
    return scene;
}
} }

namespace physx {
static bool setPostSolve(PxScene& scene,PxVulkanPostSolveCallback* callback,bool surface)
{
    auto& np=static_cast<NpScene&>(scene);
    if(np.isAPIWriteForbidden() || np.getSimulationStage()!=Sc::SimulationStage::eCOMPLETE) return false;
    NP_WRITE_CHECK(&np);
    auto& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics()) return false;
    auto& dynamics=static_cast<vk::SceneDynamics&>(*sc.getDynamicsContext());
    if(surface) dynamics.surfaceCallback=callback;
    else dynamics.volumeCallback=callback;
    return true;
}

bool PxSetVulkanSurfacePostSolveCallback(PxScene& scene,PxVulkanPostSolveCallback* callback)
{
    return setPostSolve(scene,callback,true);
}

bool PxSetVulkanVolumePostSolveCallback(PxScene& scene,PxVulkanPostSolveCallback* callback)
{
    return setPostSolve(scene,callback,false);
}
}
