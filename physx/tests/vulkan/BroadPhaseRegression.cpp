// SPDX-License-Identifier: Apache-2.0
#ifndef TEST_CUDA
#include "PxVulkanDirectGPUAPI.h"
#include "PxVulkanDeformableVolume.h"
#include "PxVulkanDeformableSurface.h"
#include "RegressionDevice.h"
#endif
#include "PxPhysicsAPI.h"
#include "extensions/PxDeformableVolumeExt.h"
#include "extensions/PxDefaultAllocator.h"
#include "extensions/PxDefaultCpuDispatcher.h"
#include "task/PxCpuDispatcher.h"
#ifdef TEST_CUDA
#include "gpu/PxGpu.h"
#else
#include "PxVulkanContext.h"
#endif
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <utility>
#include <cstdint>

using namespace physx;

#ifndef TEST_CUDA
namespace regressionDevice
{
// Keep the independent context and lifetime checks when targeting a secondary GPU.
PxScene* independentScene(PxPhysics& physics,const PxSceneDesc& desc)
{
    if(config.deviceIndex==0xffffffffu) return physics.createScene(desc);
    auto* other=PxCreateVulkanContext(PxGetFoundation(),config);
    if(!other) return nullptr;
    auto* scene=PxCreateVulkanScene(physics,desc,*other);
    other->release();
    return scene;
}
}
#endif

struct Errors : PxErrorCallback
{
    std::atomic<int> failures{0};
    const char* expectedError=nullptr;
    PxErrorCode::Enum expectedCode=PxErrorCode::eINVALID_OPERATION;
    void reportError(PxErrorCode::Enum code, const char* message, const char* file, int line) override
    {
        if(expectedError && code==expectedCode && std::strstr(message,expectedError))
        {
            expectedError=nullptr;
            return;
        }
        std::fprintf(stderr, "PhysX %d %s:%d %s\n", int(code),file,line,message);
        if(code != PxErrorCode::eDEBUG_INFO && code != PxErrorCode::ePERF_WARNING) ++failures;
    }
};

using Pair = std::pair<PxU32,PxU32>;
using Pairs = std::vector<Pair>;
static size_t referenceDuplicates=0;
struct Item
{
    bool active = false;
    PxBounds3 bounds = PxBounds3::empty();
    PxU32 group = PX_INVALID_BP_FILTER_GROUP;
    float distance = 0;
};

// Independent scalar oracle used only by this executable.
static uint32_t key(float f)
{
    uint32_t u;
    std::memcpy(&u,&f,4);
    return (u & 0x80000000u ? ~u : u ^ 0x80000000u) >> 5;
}

static bool overlap(const Item& a, const Item& b)
{
    if(!a.active || !b.active || a.group==b.group) return false;
    for(int k=0;k<3;++k)
        if(key(a.bounds.maximum[k]+a.distance)<key(b.bounds.minimum[k]-b.distance) ||
           key(b.bounds.maximum[k]+b.distance)<key(a.bounds.minimum[k]-a.distance)) return false;
    return true;
}

static bool compare(FILE* trace, unsigned frame, char event, const Pairs& expected,
                    const PxBroadPhasePair* data, PxU32 count)
{
    Pairs actual;
    for(PxU32 i=0;i<count;++i)
        actual.emplace_back(std::min(data[i].mID0,data[i].mID1),std::max(data[i].mID0,data[i].mID1));
    std::sort(actual.begin(),actual.end());
    std::fprintf(trace,"%u %c %u\n",frame,event,count);
    for(auto pair : actual) std::fprintf(trace,"%u %u\n",pair.first,pair.second);
#ifdef TEST_CUDA
    // The SDK scene calls PxgAABBManager::processFoundPairs/processLostPairs
    // to purge duplicates. The standalone CUDA path returns the pre-purge data.
    auto end=std::unique(actual.begin(),actual.end());
    referenceDuplicates+=size_t(actual.end()-end);
    actual.erase(end,actual.end());
#endif
    if(actual==expected) return true;
    std::fprintf(stderr,"frame %u %c expected %zu pairs, received %u\n",frame,event,expected.size(),count);
    size_t i=0;
    while(i<actual.size() && i<expected.size() && actual[i]==expected[i]) ++i;
    if(i<actual.size()) std::fprintf(stderr,"actual[%zu] = %u,%u\n",i,actual[i].first,actual[i].second);
    if(i<expected.size()) std::fprintf(stderr,"expected[%zu] = %u,%u\n",i,expected[i].first,expected[i].second);
    return false;
}

static bool replay(PxAABBManager& manager,FILE* trace)
{
    constexpr unsigned n=257;
    std::vector<Item> prev(n), curr(n);
    unsigned seed=12345;
    auto random = [&]() { seed = 1664525u*seed + 1013904223u; return seed; };
    auto add = [&](unsigned id, float x, float y, float z, PxU32 group, float d=0.0f)
    {
        PxVec3 p(x,y,z);
        curr[id] = {true,PxBounds3(p,p+PxVec3(1.0f)),group,d};
        manager.addObject(id,curr[id].bounds,group,d);
    };
    auto move = [&](unsigned id, float x,float y,float z,float d=0.0f)
    {
        PxVec3 p(x,y,z);
        curr[id].bounds = PxBounds3(p,p+PxVec3(1.0f));
        curr[id].distance = d;
        manager.updateObject(id,&curr[id].bounds,&curr[id].distance);
    };
    auto remove = [&](unsigned id) { curr[id].active=false; manager.removeObject(id); };
    size_t totalCreated=0,totalDeleted=0;
    for(unsigned frame=0;frame<120;++frame)
    {
        switch(frame)
        {
        case 0:
            add(0,0,0,0,PxGetBroadPhaseStaticFilterGroup());
            add(1,1,0,0,PxGetBroadPhaseDynamicFilterGroup(1));
            add(2,1,0,0,PxGetBroadPhaseDynamicFilterGroup(1));
            add(3,0,0,0,PxGetBroadPhaseStaticFilterGroup());
            break;
        case 1: move(1,3,0,0); break;
        case 2: move(1,1.25f,0,0,0.25f); break;
        case 3: remove(2); break;
        case 4: add(2,0.125f,0,0,PxGetBroadPhaseKinematicFilterGroup(3)); break;
        case 5: break;
        case 6: add(256,0,0,0,PxGetBroadPhaseDynamicFilterGroup(17)); break;
        case 7: move(256,30,0,0); move(2,31,0,0); break;
        case 8:
            for(unsigned i=4;i<256;++i) add(i,0,0,0,PxGetBroadPhaseDynamicFilterGroup(i));
            break;
        case 9:
            for(unsigned i=0;i<n;++i) move(i,float(i)*3.0f,0,0);
            break;
        default:
            for(unsigned i=0;i<n;++i)
            {
                const unsigned op=random()%64;
                if(op>24) continue;
                if(curr[i].active && op==0) { remove(i); continue; }
                const float x=float(int(random()%65)-32)*0.125f;
                const float y=float(int(random()%63)-31)*0.125f;
                const float z=float(int(random()%61)-30)*0.125f;
                const float d=float(random()%3)*0.0625f;
                if(curr[i].active) move(i,x,y,z,d);
                else add(i,x,y,z,PxGetBroadPhaseDynamicFilterGroup(i%45),d);
            }
        }
        PxBroadPhaseResults r;
        manager.updateAndFetchResults(r);
        Pairs added,lost;
        for(unsigned i=0;i<n;++i)
            for(unsigned j=i+1;j<n;++j)
            {
                if(!curr[i].active || !curr[j].active) continue;
                bool before=overlap(prev[i],prev[j]), after=overlap(curr[i],curr[j]);
                if(before!=after) (after ? added : lost).emplace_back(i,j);
            }
        if(!compare(trace,frame,'+',added,r.mCreatedPairs,r.mNbCreatedPairs) ||
           !compare(trace,frame,'-',lost,r.mDeletedPairs,r.mNbDeletedPairs)) return false;
        totalCreated+=added.size();
        totalDeleted+=lost.size();
        prev=curr;
    }
    std::printf("120 frames, %zu created, %zu lost, exact set match, %zu CUDA duplicates\n",
                totalCreated,totalDeleted,referenceDuplicates);
    return true;
}

struct Dispatcher : PxCpuDispatcher
{
    void submitTask(PxBaseTask& task) override { task.run(); task.release(); }
    uint32_t getWorkerCount() const override { return 0; }
};

static PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                            PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return PxFilterFlag::eDEFAULT;
}

#ifdef TEST_CUDA
using DeviceContext=PxCudaContextManager;
#else
using DeviceContext=PxVulkanContext;
#endif

static PxFilterFlags notifyContacts(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                                    PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT|PxPairFlag::eNOTIFY_TOUCH_FOUND|PxPairFlag::eNOTIFY_TOUCH_LOST|
          PxPairFlag::eNOTIFY_TOUCH_PERSISTS|PxPairFlag::eNOTIFY_CONTACT_POINTS;
    return PxFilterFlag::eDEFAULT;
}

struct ContactLog : PxSimulationEventCallback
{
    unsigned found=0,persist=0,lost=0,points=0,anchors=0;
    unsigned expectedPoints=1;
    bool padded=false,averagePoint=false;
    unsigned meshFaces=0,faceOrder=0;
    float faceImpulse[4]={};
    PxShape* meshSlab=nullptr;
    PxShape* secondary=nullptr;
    PxShape* boxShape=nullptr;
    unsigned boxPatches=0,boxPoints=0;
    float impulse=0,friction=0,tangent=0;
    bool valid=true;
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onContact(const PxContactPairHeader&,const PxContactPair* pairs,PxU32 count) override
    {
        for(PxU32 i=0;i<count;++i)
        {
            const auto& pair=pairs[i];
            if(pair.events&PxPairFlag::eNOTIFY_TOUCH_FOUND) ++found;
            if(pair.events&PxPairFlag::eNOTIFY_TOUCH_PERSISTS) ++persist;
            if(pair.events&PxPairFlag::eNOTIFY_TOUCH_LOST) { ++lost; continue; }
            PxContactPairPoint contacts[6];
            PxContactPairFrictionAnchor patch[8];
            const auto n=pair.extractContacts(contacts,6);
            const auto m=pair.extractFrictionAnchors(patch,8);
            const bool box=boxShape && (pair.shapes[0]==boxShape || pair.shapes[1]==boxShape);
            if(box) ++boxPatches;
            valid &= n==(box ? boxPoints : expectedPoints) && n+(padded ? pair.patchCount : 0)==pair.contactCount;
            if(averagePoint) {
                if(n<3 || n>5) { valid=false; continue; }
                PxVec3 sum(0);
                float depth=0;
                for(unsigned j=1;j<n;j++) { sum+=contacts[j].position; depth+=contacts[j].separation; }
                const float scale=1.f/float(n-1);
                valid &= (sum*scale-contacts[0].position).magnitude()<2e-6f &&
                         PxAbs(depth*scale-contacts[0].separation)<2e-6f;
            }
            if(meshFaces) {
                // The CUDA mesh kernel writes secondary face IDs at
                // unpadded offsets. Compare impulses in extraction order
                // and check Vulkan IDs against the ordinary CUDA trace.
                bool checkIds=true;
#ifdef TEST_CUDA
                checkIds=!padded || meshFaces==1;
#endif
                unsigned mask=0;
                for(unsigned j=0;j<n;j++) {
                    const auto& hit=contacts[j];
                    if(padded && j<4) faceImpulse[j]=hit.impulse.magnitude();
                    if(!checkIds) continue;
                    unsigned face=hit.internalFaceIndex0!=PX_MAX_U32 ? hit.internalFaceIndex0 : hit.internalFaceIndex1;
                    if(face>=meshFaces) valid=false;
                    else {
                        mask|=1u<<face;
                        const unsigned side=hit.internalFaceIndex0!=PX_MAX_U32 ? 0u : 1u;
                        valid &= (side ? hit.internalFaceIndex0 : hit.internalFaceIndex1)==PX_MAX_U32 &&
                                 pair.shapes[side]->getGeometry().getType()==PxGeometryType::eTRIANGLEMESH;
                        faceOrder=faceOrder*10+face*2+side+1;
                        if(!padded) faceImpulse[meshFaces==1 && j<4 ? j : face]=hit.impulse.magnitude();
                    }
                }
                valid &= (!checkIds || mask==(1u<<meshFaces)-1) && pair.patchCount==meshFaces;
            }
            if(meshSlab && !box && n==1) {
                const auto& hit=contacts[0];
                valid &= pair.patchCount==1 && PxAbs(hit.impulse.magnitude()-9.81f/60.f)<2e-6f;
                const bool first=pair.shapes[0]==meshSlab || pair.shapes[0]==secondary;
                valid &= (first || pair.shapes[1]==meshSlab || pair.shapes[1]==secondary) &&
                         (first ? hit.internalFaceIndex0 : hit.internalFaceIndex1)<13 &&
                         (first ? hit.internalFaceIndex1 : hit.internalFaceIndex0)==PX_MAX_U32;
            }
            points+=n;
            anchors+=m;
            for(unsigned j=0;j<n;++j)
            {
                const auto& c=contacts[j];
                valid &= c.position.isFinite() && c.normal.isNormalized() && c.impulse.isFinite() && PxIsFinite(c.separation);
                impulse+=c.impulse.magnitude();
            }
            for(unsigned j=0;j<m;++j)
            {
                valid &= patch[j].position.isFinite() && patch[j].impulse.isFinite();
                friction+=patch[j].impulse.magnitude();
                tangent+=patch[j].impulse.x;
            }
        }
    }
};

static PxConvexMesh* cookHull(PxPhysics& physics,const PxVec3* vertices,PxU32 count,bool gpu=true)
{
    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData=gpu;
    PxConvexMeshDesc desc;
    desc.points.data=vertices;
    desc.points.count=count;
    desc.points.stride=sizeof(PxVec3);
    desc.flags=PxConvexFlag::eCOMPUTE_CONVEX;
    auto* mesh=PxCreateConvexMesh(params,desc,physics.getPhysicsInsertionCallback());
    if(mesh && mesh->isGpuCompatible()!=gpu) { mesh->release(); return nullptr; }
    return mesh;
}

#include "HullRegression.h"
#include "IntegratedShapeRegression.h"

static PxShape* triangleSurface(PxPhysics& physics,PxMaterial& material,unsigned faces,bool gpu=true)
{
    const PxVec3 vertices[]={{-3,0.5f,-3},{0,0.5f,3},{3,0.5f,-3},
                             {-0.5f,-3,-3},{-0.5f,4,-3},{-0.5f,0.5f,3},
                             {0.5f,-3,-3},{0.5f,0.5f,3},{0.5f,4,-3},
                             {-3,-3,0.5f},{-3,4,0.5f},{3,0.5f,0.5f}};
    const PxU32 indices[]={0,1,2,3,4,5,6,7,8,9,10,11};
    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData=gpu;
    PxTriangleMeshDesc desc;
    desc.points.data=vertices;
    desc.points.count=3*faces;
    desc.points.stride=sizeof(PxVec3);
    desc.triangles.data=indices;
    desc.triangles.count=faces;
    desc.triangles.stride=3*sizeof(PxU32);
    PxTriangleMesh* mesh=PxCreateTriangleMesh(params,desc,physics.getPhysicsInsertionCallback());
    if(!mesh) return nullptr;
    auto* shape=physics.createShape(PxTriangleMeshGeometry(mesh),material);
    mesh->release();
    return shape;
}

#include "HeightFieldRegression.h"
#include "ThresholdRegression.h"
#include "AccelerationRegression.h"
#include "ModifyRegression.h"
#include "JointSceneRegression.h"
#include "D6SceneRegression.h"
#include "PgsSceneRegression.h"
#include "SceneReadRegression.h"
#include "SceneWriteRegression.h"
#include "SceneD6ReadRegression.h"
#include "SceneContactReadRegression.h"
#include "SceneSDFRegression.h"
#include "SceneArticulationRegression.h"
#include "SceneArticulationReadRegression.h"
#include "ArticulationAccessBenchmark.h"
#include "SceneLinkJointRegression.h"
#include "SceneSDFCollision.h"

enum TraceCase { Wake, Elastic, Slide, BoxDrop, BoxImpact, PlaneRest, HullRest, CapsuleRest, CapsuleImpact,
                 SphereOnHull, CapsuleOnHull, BoxOnHull, HullOnHull, SphereOnMesh, MeshCorner, MeshWake, MeshPocket, CapsuleOnMesh,
                 BoxOnMesh, HullOnMesh };
static bool testDynamicsTrace(PxPhysics& physics,DeviceContext& context,FILE* trace,TraceCase mode,int averageTrace=-1,bool replicate=true)
{
    const bool dynamicPair=mode==Elastic || mode==BoxImpact || mode==CapsuleImpact,slide=mode==Slide;
    const bool capsule=mode==CapsuleRest || mode==CapsuleImpact || mode==CapsuleOnHull || mode==CapsuleOnMesh;
    const bool hullFloor=mode==SphereOnHull || mode==CapsuleOnHull || mode==BoxOnHull || mode==HullOnHull;
    const bool polyMesh=mode==BoxOnMesh || mode==HullOnMesh;
    const unsigned faces=mode==MeshPocket ? 4 : mode==MeshCorner ? 2 : mode==SphereOnMesh || mode==MeshWake || mode==CapsuleOnMesh || polyMesh ? 1 : 0;
    const bool triangle=faces!=0;
    const bool average=averageTrace>=0;
    const bool gjkAverage=average && !triangle;
    const bool batch=gjkAverage && replicate;
    const int traceId=average ? averageTrace : int(mode);
    const bool wake=mode==Wake || mode==MeshWake;
    const bool plane=mode==PlaneRest || mode==HullRest;
    const bool boxes=polyMesh || mode==BoxDrop || mode==BoxImpact || plane || mode==BoxOnHull || mode==HullOnHull;
    Dispatcher dispatcher;
    ContactLog log,totals;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.gravity=PxVec3(faces>1 ? -2.f : 0.f,dynamicPair ? 0.f : -9.81f,faces==4 ? 3.f : 0.f);
    desc.filterShader=notifyContacts;
    desc.simulationEventCallback=&log;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    if(average) desc.flags|=PxSceneFlag::eENABLE_AVERAGE_POINT;
    if(slide) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    desc.solverType=PxSolverType::eTGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=mode==Wake ? regressionDevice::independentScene(physics,desc) : PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene) return false;
    PxConvexMesh* mesh=nullptr;
    if(mode==HullRest || mode==HullOnMesh || hullFloor)
    {
        PxVec3 vertices[8];
        for(unsigned i=0;i<8;++i) vertices[i]=PxVec3(i&1 ? 0.5f : -0.5f,i&2 ? 0.5f : -0.5f,i&4 ? 0.5f : -0.5f);
        mesh=cookHull(physics,vertices,8);
        if(!mesh) { scene->release(); return false; }
    }
    auto* material=physics.createMaterial(0.5f,0.5f,dynamicPair ? 1.f : 0.f);
    const bool resting=(triangle && !wake) || plane || mode==CapsuleRest || hullFloor;
    auto* a=physics.createRigidDynamic(PxTransform(PxVec3(0,slide || resting ? 0.5f : 2.f,0)));
    auto* b=dynamicPair ? physics.createRigidDynamic(PxTransform(PxVec3(0,0,0))) : nullptr;
    const PxTransform floorPose=plane ? PxTransform(PxVec3(0),PxQuat(0.5f,0.5f,0.5f,0.5f)) :
                                        PxTransform(PxVec3(0,-0.5f,0));
    auto* ground=dynamicPair ? nullptr : physics.createRigidStatic(floorPose);
    auto* shape=capsule ? physics.createShape(PxCapsuleGeometry(0.5f,0.75f),*material)
                     : (mode==HullRest || mode==HullOnHull || mode==HullOnMesh) ? physics.createShape(PxConvexMeshGeometry(mesh),*material)
                     : boxes ? physics.createShape(PxBoxGeometry(0.5f,0.5f,0.5f),*material)
                      : physics.createShape(PxSphereGeometry(0.5f),*material);
    if(mode==HullRest || mode==HullOnMesh) mesh->release();
    a->attachShape(*shape);
    a->setSolverIterationCounts(8,3);
    a->setLinearVelocity(PxVec3(slide ? 1.5f : 0.f,dynamicPair ? -2.f : 0.f,0));
    // The reference finish kernel shuffles across a full warp inside
    // the average branch. Use eight identical, isolated environments.
    PxRigidDynamic* peers[7]={};
    if(batch && !a->setEnvironmentID(1)) return false;
    scene->addActor(*a);
    if(batch) for(unsigned i=0;i<7;i++) {
        auto* peer=physics.createRigidDynamic(a->getGlobalPose());
        peer->setSolverIterationCounts(8,3);
        if(!peer->setEnvironmentID(i+2) || !peer->attachShape(*shape) || !scene->addActor(*peer)) return false;
        peers[i]=peer;
    }
    if(b)
    {
        if(capsule)
        {
            auto* box=physics.createShape(PxBoxGeometry(1,0.5f,1),*material);
            b->attachShape(*box);
            box->release();
        }
        else b->attachShape(*shape);
        b->setLinearVelocity(PxVec3(0,2,0));
        scene->addActor(*b);
    }
    else
    {
        auto* surface=triangle ? triangleSurface(physics,*material,faces) :
                      hullFloor ? physics.createShape(PxConvexMeshGeometry(mesh,PxMeshScale(PxVec3(4,1,3),PxQuat(PxIdentity))),*material) :
                      plane ? physics.createShape(PxPlaneGeometry(),*material) :
                              physics.createShape(PxBoxGeometry(10,0.5f,10),*material);
        if(!surface) return false;
        if(hullFloor) mesh->release();
        ground->attachShape(*surface);
        surface->release();
        scene->addActor(*ground);
    }
    shape->release();
    bool ok=true;
    for(unsigned frame=0;frame<160 && ok;++frame)
    {
        if(slide && frame<8) a->addForce(PxVec3(1.5f,0,0));
        if(wake && frame==80)
        {
            ok &= a->isSleeping();
            a->setLinearVelocity(PxVec3(0,2,0));
        }
        log=ContactLog();
        log.expectedPoints=capsule ? 2 : boxes ? 4 : triangle ? faces : 1;
        log.meshFaces=faces;
        log.padded=average && triangle;
        log.averagePoint=gjkAverage;
        log.expectedPoints+=unsigned(gjkAverage);
        PxU32 error=0;
        ok &= scene->simulate(1.f/60.f) && scene->fetchResults(true,&error) && !error && log.valid;
        if(trace)
        {
            std::fprintf(trace,"%d %u %u %u %u %u %u %u %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g ",traceId,frame,
                unsigned(a->isSleeping()),log.found,log.persist,log.lost,log.points,log.anchors,
                a->getGlobalPose().p.y,a->getLinearVelocity().y,a->getWakeCounter(),b ? b->getGlobalPose().p.y : 0.f,
                b ? b->getLinearVelocity().y : 0.f,log.impulse,log.friction,a->getGlobalPose().p.x,
                a->getLinearVelocity().x,a->getAngularVelocity().z,log.tangent,a->getGlobalPose().q.z,a->getGlobalPose().q.w);
            std::fprintf(trace,"%.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %u\n",
                a->getGlobalPose().p.z,a->getLinearVelocity().z,a->getAngularVelocity().x,a->getAngularVelocity().y,
                a->getGlobalPose().q.x,a->getGlobalPose().q.y,
                log.faceImpulse[0],log.faceImpulse[1],log.faceImpulse[2],log.faceImpulse[3],log.faceOrder);
        }
        totals.found+=log.found;
        totals.persist+=log.persist;
        totals.lost+=log.lost;
        totals.points+=log.points;
        totals.anchors+=log.anchors;
        totals.impulse+=log.impulse;
        totals.friction+=log.friction;
    }
    ok &= totals.found==(batch ? 8u : wake ? 2u : 1u) && totals.lost==(slide || mode==BoxDrop || resting ? 0u : 1u) &&
          totals.points && totals.impulse>0.f;
    if(slide) ok &= totals.friction>1.f && a->getAngularVelocity().z<0 && a->getLinearVelocity().x>0;
    else if(b) ok &= a->getLinearVelocity().y>0 && b->getLinearVelocity().y<0;
    else ok &= a->isSleeping() && totals.persist>0 && totals.anchors>0;
    if(gjkAverage) {
        const unsigned bodies=batch ? 8u : 1u;
        ok &= totals.persist==23*bodies && totals.points==24*bodies*(capsule ? 3u : 5u) &&
              totals.anchors==48*bodies;
    }
    std::printf("Scene TGS %s%s found/persist/lost %u/%u/%u, points %u, anchors %u, impulse %.9g: %s\n",
        average ? "average " : "",mode==BoxOnMesh ? "box mesh" : mode==HullOnMesh ? "hull mesh" :
        mode==CapsuleOnMesh ? "capsule mesh" : mode==MeshPocket ? "mesh pocket" : mode==MeshWake ? "mesh wake" : mode==SphereOnMesh ? "sphere mesh" : mode==MeshCorner ? "mesh corner" :
        mode==BoxOnHull ? "box hull" : mode==HullOnHull ? "hull hull" :
        hullFloor ? (capsule ? "capsule hull" : "sphere hull") : capsule ? (b ? "capsule impact" : "capsule box") :
        mode==HullRest ? "hull plane" : plane ? "box plane" :
        boxes ? (b ? "box impact" : "box drop") : slide ? "slide" : b ? "dynamic" : "wake",
        totals.found,totals.persist,totals.lost,totals.points,totals.anchors,
        totals.impulse,ok ? "PASS" : "FAIL");
    for(auto* peer:peers) if(peer) {
        ok &= peer->isSleeping() && (peer->getGlobalPose().p-a->getGlobalPose().p).magnitude()<2e-6f;
        peer->release();
    }
    a->release();
    if(b) b->release();
    if(ground) ground->release();
    material->release();
    scene->release();
    return ok;
}

// Force manager growth across a scan workgroup, swap removal of live
// contacts, edge reuse and an empty bucket. Check all surviving bodies.
// Only triangle zero touches the spheres. Twelve remote strips have
// overlapping AABBs and force a retry of the initial 8-candidate reservation.
static PxShape* cookWideSurface(PxPhysics& physics,PxMaterial& material)
{
    PxVec3 vertices[39]={{-48,0,-40},{0,0,48},{48,0,-40}};
    PxU32 indices[39];
    for(unsigned i=0;i<39;++i) indices[i]=i;
    for(unsigned i=1;i<13;++i)
    {
        const float edge=52.f+float(i);
        vertices[3*i]=PxVec3(-20,0,edge);
        vertices[3*i+1]=PxVec3(-20,0,edge+0.5f);
        vertices[3*i+2]=PxVec3(edge,0,-20);
    }
    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData=true;
    PxTriangleMeshDesc desc;
    desc.points.data=vertices;
    desc.points.count=39;
    desc.points.stride=sizeof(PxVec3);
    desc.triangles.data=indices;
    desc.triangles.count=13;
    desc.triangles.stride=3*sizeof(PxU32);
    auto* mesh=PxCreateTriangleMesh(params,desc,physics.getPhysicsInsertionCallback());
    if(!mesh) return nullptr;
    auto* shape=physics.createShape(PxTriangleMeshGeometry(mesh),material);
    mesh->release();
    return shape;
}
enum ChurnCase { BoxChurn, PlaneChurn, CapsuleChurn, MeshChurn };
static bool testManagerChurn(PxPhysics& physics,DeviceContext& context,ChurnCase mode)
{
    const bool plane=mode==PlaneChurn,capsule=mode==CapsuleChurn,mesh=mode==MeshChurn;
    Dispatcher dispatcher;
    ContactLog log;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.gravity=PxVec3(0,-9.81f,0);
    desc.filterShader=notifyContacts;
    desc.simulationEventCallback=&log;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=PxSolverType::eTGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene) return false;
    auto* material=physics.createMaterial(0.5f,0.5f,0.f);
    auto* ground=physics.createRigidStatic(mesh ? PxTransform(PxIdentity) : plane ? PxTransform(PxVec3(0),PxQuat(0.5f,0.5f,0.5f,0.5f)) :
                                                 PxTransform(PxVec3(0,-0.5f,0)));
    auto* slab=mesh ? cookWideSurface(physics,*material) : plane ? physics.createShape(PxPlaneGeometry(),*material) :
                       physics.createShape(PxBoxGeometry(30,0.5f,30),*material);
    if(!slab) { ground->release(); material->release(); scene->release(); return false; }
    ground->attachShape(*slab);
    slab->release();
    scene->addActor(*ground);
    auto* sphere=physics.createShape(PxSphereGeometry(0.5f),*material);
    PxRigidDynamic* bodies[137]={};
    // Alternate compact and extended storage with sphere managers still
    // touching. Check six-point clipped faces and persistent plane or
    // capsule manifolds across growth of the contact allocation.
    PxRigidStatic* base=nullptr;
    if(mode==BoxChurn || mesh)
    {
        base=physics.createRigidStatic(PxTransform(PxVec3(mesh ? 111.75f : 47.75f,-0.5f,0.3125f),PxQuat(0,0.6f,0,0.8f)));
        auto* support=physics.createShape(PxBoxGeometry(0.75f,0.5f,1),*material);
        base->attachShape(*support);
        support->release();
        scene->addActor(*base);
    }
    auto* probe=capsule ? physics.createShape(PxCapsuleGeometry(0.5f,0.75f),*material)
                        : physics.createShape(PxBoxGeometry(1,0.5f,1),*material);
    PxRigidDynamic* extra=nullptr;
    PxRigidDynamic* survivor=nullptr;
    PxRigidStatic* other=nullptr;
    PxShape* second=nullptr;
    bool ok=true;
    for(unsigned step=0;step<12 && ok;++step)
    {
        unsigned existing=0,added=0;
        const bool extend=step==1 || step==2 || step==6 || step==8 || step==10 || (mesh && step==9);
        if(!extend && extra) { extra->release(); extra=nullptr; }
        else if(extend && !extra)
        {
            extra=physics.createRigidDynamic(PxTransform(PxVec3(capsule ? 18.f : mesh ? 112.f : 48.f,0.5f,0)));
            ok &= extra->attachShape(*probe) && scene->addActor(*extra);
            ++added;
        }
        else if(extend) ++existing;
        // This mesh becomes the sole resident when the first batch is
        // removed. Its live manager must follow the relocated geometry.
        if(mesh && step==3)
        {
            other=physics.createRigidStatic(PxTransform(PxVec3(-160,-0.5f,0)));
            second=triangleSurface(physics,*material,1);
            survivor=physics.createRigidDynamic(PxTransform(PxVec3(-160,0.5f,0)));
            ok &= second && other->attachShape(*second) && scene->addActor(*other) &&
                  survivor->attachShape(*sphere) && scene->addActor(*survivor);
            ++added;
        }
        else if(survivor) ++existing;
        for(unsigned i=0;i<137;++i)
        {
            const bool wanted=step<2 ? i<3 : step<5 ? true : step<7 ? i%3==1 :
                              step<9 ? true : step==9 ? false : i<17;
            if(!wanted && bodies[i]) { bodies[i]->release(); bodies[i]=nullptr; }
            else if(wanted && !bodies[i])
            {
                const PxVec3 p(2.f*float(i%12)-11.f,0.5f,2.f*float(i/12)-11.f);
                auto* b=physics.createRigidDynamic(PxTransform(p));
                ok &= b->attachShape(*sphere) && scene->addActor(*b);
                bodies[i]=b;
                ++added;
            }
            else if(wanted) ++existing;
        }
        log=ContactLog();
        log.boxShape=probe;
        log.meshSlab=mesh ? slab : nullptr;
        log.secondary=second;
        log.boxPoints=capsule ? 2u : plane ? 4u : 6u;
        PxU32 error=0;
        ok &= scene->simulate(1.f/60.f) && scene->fetchResults(true,&error) && !error;
        ok &= log.valid && log.found==added && log.persist==existing && log.boxPatches==unsigned(extend) &&
              log.points==existing+added+(extend ? log.boxPoints-1 : 0u);
        if(survivor) ok &= PxAbs(survivor->getGlobalPose().p.y-0.5f)<1e-5f && survivor->getLinearVelocity().magnitude()<1e-5f;
        if(extra) ok &= extra->getGlobalPose().isValid() && extra->getLinearVelocity().isFinite();
        for(auto* body:bodies) if(body)
            ok &= PxAbs(body->getGlobalPose().p.y-0.5f)<1e-5f && body->getLinearVelocity().magnitude()<1e-5f;
        if(!ok)
            std::printf("Manager churn step %u expected %u/%u found %u/%u with %u points, error %u\n",
                step,added,existing,log.found,log.persist,log.points,error);
    }
    for(auto* body:bodies) if(body) body->release();
    if(extra) extra->release();
    if(survivor) survivor->release();
    if(other) other->release();
    if(second) second->release();
    probe->release();
    if(base) base->release();
    sphere->release();
    ground->release();
    material->release();
    scene->release();
    std::printf("Scene manager churn, 137 spheres and %s: %s\n",
                mesh ? "mesh and box PCM" : capsule ? "capsule PCM" : plane ? "plane PCM" : "six-point box patches",ok ? "PASS" : "FAIL");
    return ok;
}

#include "DeformableMaterialRegression.h"
#include "DeformableShapeRegression.h"
#ifndef TEST_CUDA
#include "VolumeActorRegression.h"
#include "SurfaceActorRegression.h"
#endif
#include "ParticleMaterialRegression.h"
#include "ParticleBufferRegression.h"

// Exercise standalone GPU broadphase and both rigid solvers.
static bool testScene(PxPhysics& physics, DeviceContext& context, bool packIDs,bool dynamics=false,
                      PxSolverType::Enum solver=PxSolverType::eTGS)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.gravity=PxVec3(0,-9.81f,0);
    if(dynamics)
    {
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
        if(solver==PxSolverType::eTGS) desc.solverType=solver;
    }
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=filter;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    PxGpuBroadPhaseDesc bpConfig;
    if(packIDs) bpConfig.gpuBroadPhaseNbBitsEnvIDX=3;
    desc.gpuBroadPhaseDesc=&bpConfig;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    PxScene* scene=physics.createScene(desc);
#else
    // Exercise the original API with its default solver and device selection.
    PxScene* scene=dynamics && solver==PxSolverType::ePGS && !packIDs ?
        regressionDevice::independentScene(physics,desc) : PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene || scene->getBroadPhaseType()!=PxBroadPhaseType::eGPU) return false;
    PxMaterial* material=physics.createMaterial(0.5f,0.5f,0.0f);
    auto* ground=physics.createRigidStatic(PxTransform(PxVec3(0,-0.5f,0)));
    auto* slab=physics.createShape(PxBoxGeometry(10,0.5f,10),*material);
    ground->attachShape(*slab);
    slab->release();
    scene->addActor(*ground);
    auto* shape=physics.createShape(PxSphereGeometry(0.5f),*material);
    PxRigidDynamic* bodies[2]={};
    bool ok=!dynamics || ((scene->getFlags()&PxSceneFlag::eENABLE_GPU_DYNAMICS) &&
                           scene->getSolverType()==solver);
    for(unsigned i=0;i<2;++i)
    {
        auto* body=physics.createRigidDynamic(PxTransform(PxVec3(0,3,0)));
        ok &= body->setEnvironmentID(i+1);
        ok &= body->attachShape(*shape);
        ok &= scene->addActor(*body);
        bodies[i]=body;
    }
    shape->release();
    for(unsigned frame=0;frame<150 && ok;++frame)
    {
        PxU32 error=0;
        const bool submitted=dynamics && packIDs ?
            scene->collide(1.0f/60.0f) && scene->fetchCollision(true) && scene->advance() :
            scene->simulate(1.0f/60.0f);
        ok &= submitted && scene->fetchResults(true,&error) && !error;
        const PxVec3 a=bodies[0]->getGlobalPose().p, b=bodies[1]->getGlobalPose().p;
        if(!a.isFinite() || !b.isFinite() || (a-b).magnitude()>0.0001f || a.y < 0.35f) ok=false;
    }
    const float height=bodies[0]->getGlobalPose().p.y;
    ok &= height>0.48f && height<0.52f;
    if(dynamics) ok &= bodies[0]->isSleeping() && bodies[1]->isSleeping();
    const char* mode=!dynamics ? "CPU" : solver==PxSolverType::ePGS ? "PGS" : "TGS";
    std::printf("PxScene GPU broadphase, dynamics=%s, packed=%d, height=%.8f, sleeping=%d: %s\n",
                mode,int(packIDs),double(height),int(bodies[0]->isSleeping()),ok ? "PASS" : "FAIL");
    for(auto* body:bodies) body->release();
    ground->release();
    material->release();
    scene->release();
    return ok;
}

#ifndef TEST_CUDA
static bool testRollback(PxVulkanContext& context, Errors& errors)
{
    PxBroadPhaseDesc desc(PxBroadPhaseType::eGPU);
    desc.mFoundLostPairsCapacity=1;
    PxBroadPhase* bp=PxCreateBroadPhase(desc,context);
    if(!bp) return false;
    PxBounds3 boxes[3];
    PxU32 ids[]={0,1,2};
    PxU32 groups[3];
    for(unsigned i=0;i<3;++i)
    {
        boxes[i]=PxBounds3(PxVec3(0),PxVec3(1));
        groups[i]=PxGetBroadPhaseDynamicFilterGroup(i);
    }
    PxBroadPhaseResults r;
    auto insert = [&](unsigned count) {
        bp->updateAndFetchResults(r,PxBroadPhaseUpdateData(ids,count,nullptr,0,nullptr,0,boxes,groups,nullptr,3));
    };
    errors.expectedError="rolled back";
    insert(3);
    bool ok=!errors.expectedError && !r.mNbCreatedPairs && !r.mNbDeletedPairs;
    insert(2);
    ok=ok && r.mNbCreatedPairs==1 && !r.mNbDeletedPairs &&
       r.mCreatedPairs[0].mID0==0 && r.mCreatedPairs[0].mID1==1;
    bp->release();
    return ok;
}

static bool testNoFallback(PxPhysics& physics,Errors& errors)
{
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    errors.expectedError="Refusing CPU substitution";
    PxScene* scene=physics.createScene(desc);
    if(scene) scene->release();
    return !scene && !errors.expectedError;
}

enum RejectCase { CpuHull, CpuMesh };
static bool testRejectedPair(PxPhysics& physics,DeviceContext& context,Errors& errors,RejectCase mode)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=filter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=PxSolverType::eTGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    auto* scene=PxCreateVulkanScene(physics,desc,context);
    if(!scene) return false;
    auto* material=physics.createMaterial(0.5f,0.5f,0.f);
    const PxVec3 vertices[]={{0,0.5f,0},{-0.5f,-0.5f,-0.5f},{0.5f,-0.5f,-0.5f},{0,-0.5f,0.5f}};
    PxShape* shape=nullptr;
    if(mode==CpuHull)
    {
        auto* mesh=cookHull(physics,vertices,4,false);
        if(mesh) { shape=physics.createShape(PxConvexMeshGeometry(mesh),*material); mesh->release(); }
    }
    else shape=triangleSurface(physics,*material,1,false);
    if(!shape) { material->release(); scene->release(); return false; }
    PxRigidActor* a=mode==CpuHull ? static_cast<PxRigidActor*>(physics.createRigidDynamic(PxTransform(PxIdentity))) :
                                   static_cast<PxRigidActor*>(physics.createRigidStatic(PxTransform(PxIdentity)));
    auto* b=physics.createRigidDynamic(PxTransform(PxVec3(0,0.8f,0)));
    a->attachShape(*shape);
    auto* probe=mode==CpuHull ? physics.createShape(PxBoxGeometry(0.5f,0.5f,0.5f),*material) :
                               physics.createShape(PxSphereGeometry(0.5f),*material);
    b->attachShape(*probe);
    probe->release();
    shape->release();
    scene->addActor(*a);
    scene->addActor(*b);
    PxU32 state=0;
    errors.expectedCode=PxErrorCode::eINTERNAL_ERROR;
    errors.expectedError=mode==CpuHull ? "incompatible convex hull or allocation failure" :
                         "GPU mesh cooking data";
    bool ok=scene->simulate(1.f/60.f) && scene->fetchResults(true,&state);
    ok &= !errors.expectedError && state==PxU32(PxErrorCode::eINTERNAL_ERROR);
    errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
    errors.expectedError=nullptr;
    a->release();
    b->release();
    material->release();
    scene->release();
    return ok;
}

static bool testSceneOverflow(PxPhysics& physics,DeviceContext& context,Errors& errors)
{
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=filter;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.gpuDynamicsConfig.foundLostPairsCapacity=1;
    PxScene* scene=regressionDevice::config.deviceIndex==0xffffffffu ?
        physics.createScene(desc) : PxCreateVulkanScene(physics,desc,context);
    if(!scene || scene->getBroadPhaseType()!=PxBroadPhaseType::eGPU) return false;
    auto* material=physics.createMaterial(0.5f,0.5f,0.0f);
    auto* shape=physics.createShape(PxSphereGeometry(0.5f),*material);
    PxRigidDynamic* bodies[3]={};
    for(auto& body:bodies)
    {
        body=physics.createRigidDynamic(PxTransform(PxIdentity));
        body->attachShape(*shape);
        scene->addActor(*body);
    }
    shape->release();
    PxU32 errorState=0;
    errors.expectedError="rolled back";
    bool ok=scene->simulate(1.0f/60.0f) && scene->fetchResults(true,&errorState);
    ok &= !errors.expectedError && errorState!=0;
    for(auto* body:bodies) body->release();
    material->release();
    scene->release();
    return ok;
}
#endif

int main(int argc,char** argv)
{
#ifdef TEST_CUDA
    if(argc!=3) return 2;
#else
    if(!regressionDevice::parse(argc,argv,3)) return 2;
#endif
    const bool benchmarkAccess=!std::strcmp(argv[2],"--bench-articulation");
#ifdef _MSC_VER
    FILE* trace=nullptr;
    if(fopen_s(&trace,argv[1],"wb")!=0) return 3;
#else
    FILE* trace=std::fopen(argv[1],"wb");
#endif
    if(!trace) return 3;
    PxDefaultAllocator allocator;
    Errors errors;
    PxFoundation* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 4;
    PxPhysics* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    if(!physics) return 5;
    PxBroadPhaseDesc desc(PxBroadPhaseType::eGPU);
    desc.mContextID=123;
#ifdef TEST_CUDA
#ifdef _WIN32
    struct LocalGpuModule : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } gpuModule;
    PxSetPhysXGpuLoadHook(&gpuModule);
#endif
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    if(!context || !context->contextIsValid()) return 6;
    desc.mContextManager=context;
    auto* bp=PxCreateBroadPhase(desc);
    std::puts("CUDA reference");
#else
    auto& config=regressionDevice::config;
    config.enableValidation=!benchmarkAccess;
    auto* context=PxCreateVulkanContext(*foundation,config);
    if(!context) return 6;
    auto* bp=PxCreateBroadPhase(desc,*context);
    regressionDevice::report(*context);
#endif
    if(!bp || bp->getType()!=PxBroadPhaseType::eGPU || bp->getContextID()!=123) return 7;
    if(benchmarkAccess)
    {
        const bool passed=sceneart::benchmarkAccess(*physics,*context,trace);
        bp->release();
        context->release();
        physics->release();
        foundation->release();
        return std::fclose(trace)==0 && passed && !errors.failures?0:10;
    }
    auto* manager=PxCreateAABBManager(*bp);
    if(!manager) return 8;
    bool ok=replay(*manager,trace);
    manager->release();
    ParticleReleaseCheck particleReleases;
    ok &= particleReleases.start(*physics,*context);
    ok &= testDeformableShapes(*physics);
    ok &= testDeformableMaterials(*physics,*context);
    ok &= testPBDMaterials(*physics,*context);
#ifndef TEST_CUDA
    ok &= testSurfaceActor(*physics,*context,&errors.expectedError);
    ok &= testVolumeActor(*physics,*context,&errors.expectedError);
    ok &= testVulkanParticleBuffers(*physics,*context,errors);
#endif
    ok &= testScene(*physics,*context,false);
    ok &= testScene(*physics,*context,true);
    ok &= testScene(*physics,*context,false,true);
    ok &= testScene(*physics,*context,true,true);
    ok &= testScene(*physics,*context,false,true,PxSolverType::ePGS);
    ok &= testScene(*physics,*context,true,true,PxSolverType::ePGS);
#ifdef _MSC_VER
    FILE* dynamics=nullptr;
    if(fopen_s(&dynamics,argv[2],"wb")!=0) return 3;
#else
    FILE* dynamics=std::fopen(argv[2],"wb");
#endif
    if(!dynamics) return 3;
    ok &= testDynamicsTrace(*physics,*context,dynamics,Wake);
    ok &= testDynamicsTrace(*physics,*context,dynamics,Elastic);
    ok &= testDynamicsTrace(*physics,*context,dynamics,Slide);
    ok &= testDynamicsTrace(*physics,*context,dynamics,BoxDrop);
    ok &= testDynamicsTrace(*physics,*context,dynamics,BoxImpact);
    ok &= testDynamicsTrace(*physics,*context,dynamics,PlaneRest);
    ok &= testDynamicsTrace(*physics,*context,dynamics,HullRest);
    ok &= testDynamicsTrace(*physics,*context,dynamics,CapsuleRest);
    ok &= testDynamicsTrace(*physics,*context,dynamics,CapsuleImpact);
    ok &= testDynamicsTrace(*physics,*context,dynamics,SphereOnHull);
    ok &= testDynamicsTrace(*physics,*context,dynamics,CapsuleOnHull);
    ok &= testDynamicsTrace(*physics,*context,dynamics,BoxOnHull);
    ok &= testDynamicsTrace(*physics,*context,dynamics,HullOnHull);
    ok &= testDynamicsTrace(*physics,*context,dynamics,SphereOnMesh);
    ok &= testDynamicsTrace(*physics,*context,dynamics,MeshCorner);
    ok &= testDynamicsTrace(*physics,*context,dynamics,MeshWake);
    ok &= testDynamicsTrace(*physics,*context,dynamics,MeshPocket);
    ok &= testDynamicsTrace(*physics,*context,dynamics,CapsuleOnMesh);
    ok &= testDynamicsTrace(*physics,*context,dynamics,BoxOnMesh);
    ok &= testDynamicsTrace(*physics,*context,dynamics,HullOnMesh);
    int traceId=20;
    for(auto mode : {SphereOnMesh,MeshCorner,MeshWake,MeshPocket,CapsuleOnMesh,BoxOnMesh,HullOnMesh,
                     CapsuleRest,CapsuleOnHull,BoxOnHull,HullOnHull})
        ok &= testDynamicsTrace(*physics,*context,dynamics,mode,traceId++);
    ok &= testHullBatch(*physics,*context,dynamics);
    ok &= testHeightField(*physics,*context,dynamics);
    ok &= testHeightField(*physics,*context,dynamics,true);
    ok &= testFieldUpdates(*physics,*context,dynamics);
    for(auto solver : {PxSolverType::eTGS,PxSolverType::ePGS}) {
        std::printf("Scene reports %s\n",solver==PxSolverType::ePGS ? "PGS" : "TGS");
        for(auto kind : {thresholds::Single,thresholds::Dynamic,thresholds::Kinematic,
                         thresholds::Many,thresholds::Compound,thresholds::Corner}) {
            ok &= thresholds::test(*physics,*context,dynamics,kind,solver);
#ifndef TEST_CUDA
            if(kind!=thresholds::Dynamic) ok &= thresholds::test(*physics,*context,nullptr,kind,solver);
#endif
        }
        for(unsigned mode=0;mode<6;mode++) {
            if(mode==2 && solver==PxSolverType::ePGS) continue; // TGS substep forces only
            ok &= accelerations::test(*physics,*context,dynamics,mode,solver);
        }
        modification::Motion baseline[12]={};
        for(auto kind : {modification::Mixed,modification::Single,modification::Split,modification::Corner,
                         modification::PaddedCorner,modification::AverageSplit,modification::Dynamic,modification::Swap})
            ok &= modification::test(*physics,*context,dynamics,kind,baseline,errors,solver);
#ifndef TEST_CUDA
        for(auto kind : {modification::Churn,modification::AverageSplit,modification::Invalid})
            ok &= modification::test(*physics,*context,nullptr,kind,baseline,errors,solver);
#endif
    }
    for(auto solver : {PxSolverType::eTGS,PxSolverType::ePGS}) {
        std::printf("Scene solver %s\n",solver==PxSolverType::ePGS ? "PGS" : "TGS");
        for(auto kind : {jointscene::WorldB,jointscene::WorldA,jointscene::Dynamic,jointscene::Moving,
                         jointscene::Break,jointscene::Loaded,jointscene::Custom,jointscene::Churn,jointscene::MovingRow,
                         jointscene::D6Dynamic,jointscene::D6Moving,jointscene::D6Loaded,jointscene::D6Churn})
            ok &= jointscene::test(*physics,*context,dynamics,kind,solver);
        for(unsigned count : {942u,943u}) ok &= jointscene::batch(*physics,*context,dynamics,count,solver);
        ok &= d6scene::test(*physics,*context,dynamics,solver);
    }
    for(unsigned mode=0;mode<pgsscene::Count;mode++)
        ok &= pgsscene::test(*physics,*context,dynamics,pgsscene::Mode(mode));
    for(auto solver : {PxSolverType::eTGS,PxSolverType::ePGS})
        ok &= integratedQueries(*physics,*context,dynamics,solver);
    auto directCases=[&](FILE* file,bool directMode) {
        for(auto solver : {PxSolverType::eTGS,PxSolverType::ePGS})
            if(!sceneread::test(*physics,*context,file,solver,directMode)) { std::puts("scene rigid reads failed"); ok=false; }
        for(unsigned mode=0;mode<3;++mode)
            if(!sceneread::writeTrace(*physics,*context,file,mode,directMode)) { std::puts("scene rigid writes failed"); ok=false; }
        for(auto solver : {PxSolverType::eTGS,PxSolverType::ePGS})
            if(!scened6::traceReads(*physics,*context,file,solver,directMode)) { std::puts("D6 direct reads failed"); ok=false; }
        for(auto solver : {PxSolverType::eTGS,PxSolverType::ePGS})
            for(bool mixed:{false,true})
                if(!scenecontacts::run(*physics,*context,file,solver,mixed,directMode)) { std::puts("direct contacts failed"); ok=false; }
        for(bool skew:{false,true})
            if(!scenesdf::run(*physics,*context,file,skew,directMode)) { std::puts("direct SDF failed"); ok=false; }
    };
#ifdef TEST_CUDA
    directCases(dynamics,true);
#else
    directCases(dynamics,false);
    // Keep the native SDK trace intact and compare the resident path
    // with exactly the same stock CUDA rows, including SDF gradients.
    const std::string residentName=std::string(argv[2])+".direct";
#ifdef _MSC_VER
    FILE* resident=nullptr;
    if(fopen_s(&resident,residentName.c_str(),"wb")!=0) return 3;
#else
    FILE* resident=std::fopen(residentName.c_str(),"wb");
    if(!resident) return 3;
#endif
    directCases(resident,true);
    ok &= std::fclose(resident)==0;
#endif
    for(auto solver:{PxSolverType::eTGS,PxSolverType::ePGS})
        for(unsigned mode=0;mode<3;++mode)
            for(bool edit:{false,true})
                if(!scenesdf::collide(*physics,*context,solver,edit,dynamics,mode))
                {
                    std::fprintf(stderr,"SDF collision failed solver %u mode %u edit %d\n",unsigned(solver),mode,edit);
                    ok=false;
                }
    for(bool dual:{false,true})
        for(auto solver:{PxSolverType::eTGS,PxSolverType::ePGS})
            if(!scenesdf::mirrored(*physics,*context,dual,solver,dynamics)) { std::puts("SDF reflection failed"); ok=false; }
    ok &= sceneart::test(*physics,*context,dynamics);
    for(unsigned mode=0;mode<12;++mode)
        if(!sceneart::artReads(*physics,*context,dynamics,mode)) { std::puts("articulation reads failed"); ok=false; }
    ok &= sceneart::linkScenes(*physics,*context,dynamics);
    ok &= sceneart::externalJoints(*physics,*context,dynamics);
    ok &= std::fclose(dynamics)==0;
    ok &= testManagerChurn(*physics,*context,BoxChurn);
    ok &= testManagerChurn(*physics,*context,PlaneChurn);
    ok &= testManagerChurn(*physics,*context,CapsuleChurn);
    ok &= testManagerChurn(*physics,*context,MeshChurn);
#ifndef TEST_CUDA
    // No use of full-warp intrinsics in Vulkan. Exercise an isolated
    // manager too, including the scene that stalls the CUDA reference.
    for(auto mode : {CapsuleRest,CapsuleOnHull,BoxOnHull,HullOnHull})
        ok &= testDynamicsTrace(*physics,*context,nullptr,mode,0,false);
    if(!testRollback(*context,errors)) { std::puts("rollback failed"); ok=false; }
    if(!sceneart::jacobianWide(*physics,*context)) { std::puts("articulation wide Jacobian failed"); ok=false; }
    if(!sceneart::comLong(*physics,*context)) { std::puts("articulation COM failed"); ok=false; }
    if(!sceneart::artReadEdges(*physics,*context)) { std::puts("articulation read edge cases failed"); ok=false; }
    if(!sceneread::edgeCases(*physics,*context)) { std::puts("scene read edge cases failed"); ok=false; }
    if(!sceneread::writeEdges(*physics,*context)) { std::puts("scene write edge cases failed"); ok=false; }
    if(!scened6::edgeCases(*physics,*context)) { std::puts("D6 read edge cases failed"); ok=false; }
    for(bool edited:{false,true})
    {
        if(!scenesdf::mixed(*physics,*context,edited)) { std::puts("mixed SDF scene failed"); ok=false; }
        for(auto solver:{PxSolverType::eTGS,PxSolverType::ePGS})
            if(!scenesdf::largePair(*physics,*context,edited,solver)) { std::puts("large SDF pair failed"); ok=false; }
    }
    if(!scenecontacts::stress(*physics,*context)) { std::puts("contact scan stress failed"); ok=false; }
    if(!testNoFallback(*physics,errors)) { std::puts("CPU substitution guard failed"); ok=false; }
    for(auto mode : {CpuHull,CpuMesh})
        if(!testRejectedPair(*physics,*context,errors,mode)) { std::puts("geometry guard failed"); ok=false; }
    if(!testSceneOverflow(*physics,*context,errors)) { std::puts("scene overflow guard failed"); ok=false; }
    // A live broadphase holds a strong context reference.
    context->release();
    bp->release();
#else
    bp->release();
    context->release();
#endif
    physics->release();
    ok &= particleReleases.verify();
    foundation->release();
    if(std::fclose(trace)!=0) return 9;
    return ok && !errors.failures ? 0 : 10;
}
