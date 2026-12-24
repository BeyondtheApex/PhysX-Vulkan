// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#include <geometry/PxConvexCoreGeometry.h>
#ifdef TEST_CORE_BATCH
#define TEST_CORE_HULL
#define TEST_CORE_DRIVEN
#endif
#ifdef TEST_CORE_HULL
#include <cooking/PxCooking.h>
#endif

namespace {
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT|PxPairFlag::eNOTIFY_TOUCH_FOUND|PxPairFlag::eNOTIFY_TOUCH_LOST|
          PxPairFlag::eNOTIFY_TOUCH_PERSISTS|PxPairFlag::eNOTIFY_CONTACT_POINTS;
#ifdef TEST_CORE_DRIVEN
    flags.clear(PxPairFlag::eSOLVE_CONTACT);
#endif
    return PxFilterFlag::eDEFAULT;
}
struct World : PxSimulationEventCallback
{
    PxScene* scene=nullptr;
    PxRigidDynamic* actor=nullptr;
    PxRigidStatic* support=nullptr;
    PxMaterial* material=nullptr;
    PxVec4 points[12];
    PxU32 events=0,count=0;
    bool valid=true,found=false;
    ~World()
    {
        PX_RELEASE(scene);
        PX_RELEASE(actor);
        PX_RELEASE(support);
        PX_RELEASE(material);
    }
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,const PxU32) override {}
    void onContact(const PxContactPairHeader& h,const PxContactPair* pairs,PxU32 n) override
    {
        if(n!=1 || events || pairs[0].contactCount>4) { valid=false; return; }
        events=PxU32(pairs[0].events);
        PxContactPairPoint data[4];
        count=pairs[0].extractContacts(data,4);
        if(count!=pairs[0].contactCount) valid=false;
        if(count && (events&PxPairFlag::eNOTIFY_TOUCH_FOUND)) found=true;
        const float sign=h.actors[0]==actor?1.f:-1.f;
        for(PxU32 i=0;i<count;++i)
        {
            points[3*i]=PxVec4(data[i].position,data[i].separation);
            points[3*i+1]=PxVec4(sign*data[i].normal,0);
            points[3*i+2]=PxVec4(sign*data[i].impulse,0);
        }
    }
};

enum Kind { Point,Segment,Box,Ellipsoid,Cylinder,Cone,Sphere,Capsule,Block
#ifdef TEST_CORE_HULL
    ,Hull,Prism,ScaledPrism
#endif
};
bool shape(PxRigidActor& actor,PxMaterial& mat,Kind k)
{
    const auto add=[&](const PxGeometry& g){return PxRigidActorExt::createExclusiveShape(actor,g,mat)!=nullptr;};
    const float m=.0625f;
    switch(k)
    {
        case Point: return add(PxConvexCoreGeometry(PxConvexCore::Point(),.3125f));
        case Segment: return add(PxConvexCoreGeometry(PxConvexCore::Segment(.5f),m));
        case Box: return add(PxConvexCoreGeometry(PxConvexCore::Box(.5f,.375f,.25f),m));
        case Ellipsoid: return add(PxConvexCoreGeometry(PxConvexCore::Ellipsoid(.25f,.1875f,.125f),m));
        case Cylinder: return add(PxConvexCoreGeometry(PxConvexCore::Cylinder(.5f,.1875f),m));
        case Cone: return add(PxConvexCoreGeometry(PxConvexCore::Cone(.5f,.1875f),m));
        case Sphere: return add(PxSphereGeometry(.3125f));
        case Capsule: return add(PxCapsuleGeometry(.125f,.25f));
        case Block: return add(PxBoxGeometry(.25f,.25f,.25f));
#ifdef TEST_CORE_HULL
        case Hull: case Prism: case ScaledPrism:
        {
            // Eight points on each prism cap exercise incremental face
            // reduction. Both the normal and the tilted scale keep X fixed.
            const PxVec3 ring[]={{0,.25f,0},{0,.1875f,.1875f},{0,0,.25f},{0,-.1875f,.1875f},
                {0,-.25f,0},{0,-.1875f,-.1875f},{0,0,-.25f},{0,.1875f,-.1875f}};
            const PxU32 n=k==Hull?4:8;
            PxVec3 vertices[16];
            for(PxU32 i=0;i<2*n;i++)
            {
                const float x=i<n?-.25f:.25f;
                vertices[i]=k==Hull?PxVec3(x,i&1?.25f:-.25f,i&2?.25f:-.25f):ring[i%8]+PxVec3(x,0,0);
            }
            PxConvexMeshDesc desc;
            desc.points.count=2*n;
            desc.points.stride=sizeof(PxVec3);
            desc.points.data=vertices;
            desc.flags=PxConvexFlag::eCOMPUTE_CONVEX;
            PxCookingParams params{PxTolerancesScale()};
            params.buildGPUData=true;
            auto* hull=PxCreateConvexMesh(params,desc,PxGetPhysics().getPhysicsInsertionCallback());
            if(!hull) return false;
            PxMeshScale scale;
            if(k==ScaledPrism) scale=PxMeshScale(PxVec3(1,.75f,1.25f),PxQuat(.375f,PxVec3(1,0,0)));
            const bool ok=add(PxConvexMeshGeometry(hull,scale));
            hull->release();
            return ok;
        }
#endif
    }
    return false;
}

#ifdef TEST_CORE_BATCH
// Cross two dispatch groups and interleave both hull queues, PCM and
// uncached pairs. A different subset of managers leaves on each step.
struct Batch final : World
{
    static constexpr PxU32 size=160;
    World rows[size];
    void onContact(const PxContactPairHeader& h,const PxContactPair* pairs,PxU32 n) override
    {
        auto* row=static_cast<World*>(h.actors[0]->userData);
        if(!row || row!=h.actors[1]->userData) { valid=false; return; }
        row->onContact(h,pairs,n);
    }
    ~Batch() { PX_RELEASE(scene); }
};

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    Batch batch;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.filterShader=filter;
    desc.simulationEventCallback=&batch;
    desc.gravity=PxVec3(0);
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode?PxSolverType::eTGS:PxSolverType::ePGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    batch.scene=sdk.createScene(desc);
#else
    batch.scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
    batch.material=sdk.createMaterial(.375f,.25f,0);
    if(!batch.scene || !batch.material) return false;
    PxVec3 centers[Batch::size];
    for(PxU32 i=0;i<Batch::size;++i)
    {
        auto& w=batch.rows[i];
        Kind a=Sphere,b=Point;
        float dx=.625f;
        switch(i%32)
        {
            case 0: a=Block; b=Block; dx=.5f; break;
            case 1: a=Block; b=Capsule; dx=.625f; break;
            case 2: a=Hull; b=Sphere; dx=.5625f; break;
            case 3: a=Hull; b=Block; dx=.5f; break;
            case 4: a=Sphere; b=Sphere; break;
            case 5: a=Hull; b=Point; dx=.5625f; break;
            case 6: a=Box; b=Box; break;
            case 7: a=Cylinder; b=Sphere; break;
            case 8: a=Segment; b=Sphere; break;
        }
        const PxVec3 origin(0,float(i%16)*3,float(i/16)*3);
        centers[i]=origin+PxVec3(dx-.00390625f,0,0);
        w.support=sdk.createRigidStatic(PxTransform(origin));
        w.actor=sdk.createRigidDynamic(PxTransform(centers[i]));
        if(!w.support || !w.actor || !shape(*w.support,*batch.material,a) ||
           !shape(*w.actor,*batch.material,b)) return false;
        w.actor->userData=w.support->userData=&w;
        if(!batch.scene->addActor(*w.support) || !batch.scene->addActor(*w.actor)) return false;
    }
    for(PxU32 frame=0;frame<8;frame++)
    {
        for(PxU32 i=0;i<Batch::size;++i)
        {
            auto& w=batch.rows[i];
            w.events=w.count=0;
            for(auto& point:w.points) point=PxVec4(0.f);
            const bool leave=frame==4 || (frame%4!=0 && (i+frame)%5==0);
            w.actor->setGlobalPose(PxTransform(centers[i]+PxVec3(leave?1.f:0.f,0,0)));
        }
        batch.scene->simulate(1.f/64.f);
        PxU32 error=0;
        if(!batch.scene->fetchResults(true,&error) || error || !batch.valid) return false;
        for(auto& w:batch.rows)
        {
            const PxVec4 status(float(w.events),float(w.count),float(w.found),0);
            if(!w.valid || !w.found || (frame==4 && w.count) ||
               !trace.compare(&status,1,frame,"events") || !trace.compare(w.points,12,frame,"contacts")) return false;
        }
    }
    return true;
}
#else
struct Case
{
    Kind base,body;
    bool side;
    float separation,offset,twist;
};
const Case cases[]={
#ifdef TEST_CORE_HULL
    {Hull,Point,false,.5625f,0,0}, {Segment,Hull,true,.3125f,.0625f,0},
    {Hull,Box,false,.5625f,.03125f,0}, {Box,Hull,false,.5625f,.0625f,.375f},
    {Hull,Ellipsoid,false,.5625f,0,0}, {Hull,Cylinder,false,.5625f,0,0},
    {Hull,Cone,false,.5625f,.03125f,0}, {Prism,Box,false,.5625f,0,0},
    {Cylinder,Prism,false,.5625f,.03125f,.375f}, {Prism,Segment,true,.3125f,.0625f,0},
    {ScaledPrism,Box,false,.5625f,.03125f,0}, {Cylinder,ScaledPrism,false,.5625f,-.0625f,.5f}
#else
    // Single witnesses and all six core shapes against primitives.
    {Sphere,Point,false,.625f,0,0}, {Sphere,Segment,false,.625f,0,0},
    {Sphere,Box,false,.625f,.03125f,0}, {Sphere,Ellipsoid,false,.625f,0,0},
    {Sphere,Cylinder,false,.625f,0,0}, {Sphere,Cone,false,.625f,0,0},
    // Parallel segments with coincident and staggered endpoints, a
    // crossed pair, edge vs face and two overlapping rectangular faces.
    {Segment,Segment,true,.125f,0,0}, {Capsule,Segment,true,.1875f,.125f,0},
    {Segment,Capsule,true,.1875f,0,.875f}, {Block,Segment,true,.3125f,.125f,0},
    {Box,Capsule,true,.375f,-.0625f,0}, {Cylinder,Cylinder,true,.5f,.09375f,0},
    {Block,Box,false,.5625f,.03125f,0}, {Box,Block,false,.5625f,.0625f,.375f},
    {Box,Box,false,.625f,-.03125f,.5f}, {Box,Box,true,.5f,.03125f,0},
    // Cap clipping and mixed curved features in both pair orientations.
    {Box,Cylinder,false,.625f,.03125f,0}, {Cylinder,Cone,false,.625f,0,0},
    {Cone,Point,false,.625f,0,0}, {Ellipsoid,Sphere,false,.625f,.03125f,0},
    {Ellipsoid,Ellipsoid,true,.5f,0,0}, {Point,Box,false,.625f,.03125f,0},
    {Box,Cone,false,.625f,.0625f,.25f}, {Cylinder,Block,true,.5f,-.125f,0}
#endif
};
constexpr PxU32 perSolver=sizeof(cases)/sizeof(cases[0]);

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    const Case& test=cases[mode%perSolver];
    const PxVec3 axis=test.side?PxVec3(0,1,0):PxVec3(1,0,0);
    const PxVec3 tangent=test.side?PxVec3(1,0,0):PxVec3(0,1,0);
    const PxVec3 origin(.25f,-.125f,.0625f);
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.filterShader=filter;
    desc.simulationEventCallback=&w;
    desc.gravity=-9.8125f*axis;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode<perSolver?PxSolverType::ePGS:PxSolverType::eTGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
    if(!w.scene) return false;
    w.material=sdk.createMaterial(.375f,.25f,0);
    w.support=sdk.createRigidStatic(PxTransform(origin));
    const PxVec3 p=origin+(test.separation-.00390625f)*axis+test.offset*tangent;
    w.actor=sdk.createRigidDynamic(PxTransform(p,PxQuat(test.twist,axis)));
    if(!w.actor || !w.support || !w.material || !shape(*w.actor,*w.material,test.body) ||
       !shape(*w.support,*w.material,test.base)) return false;
    w.actor->setMass(1.5f);
    w.actor->setMassSpaceInertiaTensor(PxVec3(.25f,.3125f,.375f));
    w.actor->setLinearVelocity(-.25f*axis+.125f*tangent+PxVec3(0,0,.0625f));
    if(!w.scene->addActor(*w.support) || !w.scene->addActor(*w.actor)) return false;
    for(PxU32 frame=0;frame<8;++frame)
    {
#ifdef TEST_CORE_DRIVEN
        // Progress into the uninflated cores, then separate and re-enter.
        // Identical prescribed inputs isolate the GJK to EPA transition and
        // contact reduction from accumulated solver error.
        const float offset[]={0,.00390625f,.0625f,.125f,.1875f,.25f,-1.f,.03125f};
        w.actor->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);
        w.actor->setLinearVelocity(PxVec3(0.f));
        w.actor->setGlobalPose(PxTransform(p-axis*offset[frame]+tangent*(float(frame)/512.f),
                                            PxQuat(test.twist,axis)));
#endif
        w.events=w.count=0;
        for(auto& point:w.points) point=PxVec4(0.f);
        w.scene->simulate(1.f/64.f);
        PxU32 error=0;
        if(!w.scene->fetchResults(true,&error) || error || !w.valid) return false;
        const PxTransform t=w.actor->getGlobalPose();
        const PxVec4 body[]={PxVec4(t.p,float(w.count)),PxVec4(t.q.x,t.q.y,t.q.z,t.q.w),
            PxVec4(w.actor->getLinearVelocity(),float(w.events)),PxVec4(w.actor->getAngularVelocity(),0)};
        if(!trace.compare(w.points,12,frame,"contacts") || !trace.compare(body,4,frame,"body")) return false;
    }
    return w.found;
}
#endif
}

int main(int argc,char** argv)
{
#ifdef TEST_CORE_BATCH
    const PxU32 modes[]={0,1};
    return sceneTraceMain(argc,argv,"Convex core batch",modes,run);
#else
    PxU32 modes[perSolver*2];
    for(PxU32 i=0;i<perSolver*2;++i) modes[i]=i;
#ifdef TEST_CORE_HULL
    return sceneTraceMain(argc,argv,"Convex core hull contacts",modes,run);
#else
#ifdef TEST_CORE_DRIVEN
    return sceneTraceMain(argc,argv,"Convex core driven",modes,run);
#else
    return sceneTraceMain(argc,argv,"Convex core contacts",modes,run);
#endif
#endif
#endif
}
