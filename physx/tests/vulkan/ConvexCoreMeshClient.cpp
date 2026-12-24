// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#include "SDFCook.h"
#include <geometry/PxConvexCoreGeometry.h>

#if defined(TEST_CORE_MESH_SDF_DIAGNOSTIC) && !defined(TEST_CORE_MESH_MIXED)
#error SDF diagnostics require TEST_CORE_MESH_MIXED
#endif
namespace {
#ifdef TEST_CORE_MESH_SDF_DIAGNOSTIC
std::FILE* details=nullptr;
bool dumpSdf(const PxContactPair& pair)
{
    PxContactPairPoint contacts[768];
    const PxU32 count=pair.extractContacts(contacts,768);
    if(count!=pair.contactCount || std::fwrite(&count,sizeof(count),1,details)!=1) return false;
    PxU32 first=count,zero=0,same=0;
    for(PxU32 i=0;i<count;++i)
    {
        const PxContactPairPoint& pt=contacts[i];
        const PxVec4 row[]={PxVec4(pt.position,pt.separation),PxVec4(pt.normal,0),PxVec4(pt.impulse,0)};
        if(std::fwrite(row,sizeof(PxVec4),3,details)!=3) return false;
        if(pt.normal.isZero())
        {
            if(first==count) first=i;
            ++zero;
            if(contacts[first].position==pt.position && contacts[first].separation==pt.separation) ++same;
        }
    }
    std::printf("SDF contacts=%u zero=%u identical_zeros=%u first=%u\n",count,zero,same,first);
    return true;
}
#endif
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT|PxPairFlag::eNOTIFY_TOUCH_FOUND|PxPairFlag::eNOTIFY_TOUCH_LOST|
          PxPairFlag::eNOTIFY_TOUCH_PERSISTS|PxPairFlag::eNOTIFY_CONTACT_POINTS;
#ifdef TEST_CORE_MESH_CONTACTS
    flags.clear(PxPairFlag::eSOLVE_CONTACT);
#endif
    return PxFilterFlag::eDEFAULT;
}
struct World final : PxSimulationEventCallback
{
    PxScene* scene=nullptr;
    PxRigidDynamic* actor=nullptr;
    PxRigidStatic* terrain=nullptr;
    PxMaterial* material=nullptr;
#ifdef TEST_CORE_HEIGHTFIELD
    PxHeightField* mesh=nullptr;
#else
    PxTriangleMesh* mesh=nullptr;
#endif
    PxVec4 points[64][3];
#ifdef TEST_CORE_MESH_MIXED
    PxRigidDynamic* sphere=nullptr;
    PxRigidDynamic* field=nullptr;
    PxRigidStatic* base=nullptr;
    PxTriangleMesh* box=nullptr;
    PxVec4 other[2];
#endif
    PxU32 events=0,count=0;
    bool valid=true,found=false;
    ~World()
    {
        PX_RELEASE(scene);
#ifdef TEST_CORE_MESH_MIXED
        PX_RELEASE(sphere);
        PX_RELEASE(field);
        PX_RELEASE(base);
        PX_RELEASE(box);
#endif
        PX_RELEASE(actor);
        PX_RELEASE(terrain);
        PX_RELEASE(mesh);
        PX_RELEASE(material);
    }
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,const PxU32) override {}
    void onContact(const PxContactPairHeader& h,const PxContactPair* pairs,PxU32 n) override
    {
#ifdef TEST_CORE_MESH_MIXED
        if(h.actors[0]!=actor && h.actors[1]!=actor)
        {
            if(n!=1) { valid=false; return; }
            const PxU32 index=PxU32(h.actors[0]==field || h.actors[1]==field);
#ifdef TEST_CORE_MESH_SDF_DIAGNOSTIC
            if(index==1 && !dumpSdf(pairs[0])) { valid=false; return; }
#endif
            PxContactPairPoint pt;
            const bool point=pairs[0].extractContacts(&pt,1)!=0;
            other[index]=PxVec4(float(pairs[0].contactCount),float(PxU32(pairs[0].events)),
                float(point && (pt.internalFaceIndex0!=PX_MAX_U32 || pt.internalFaceIndex1!=PX_MAX_U32)),
                point ? pt.separation : 0.f);
            return;
        }
#else
        PX_UNUSED(h);
#endif
        if(n!=1 || events || pairs[0].contactCount>64) { valid=false; return; }
        events=PxU32(pairs[0].events);
        PxContactPairPoint data[64];
        count=pairs[0].extractContacts(data,64);
        if(count!=pairs[0].contactCount) valid=false;
        if(count && (events&PxPairFlag::eNOTIFY_TOUCH_FOUND)) found=true;
        for(PxU32 i=0;i<count;++i)
        {
            points[i][0]=PxVec4(data[i].position,data[i].separation);
            points[i][1]=PxVec4(data[i].normal,float(data[i].internalFaceIndex0!=PX_MAX_U32));
            points[i][2]=PxVec4(data[i].impulse,float(data[i].internalFaceIndex1!=PX_MAX_U32));
        }
    }
};

#ifdef TEST_CORE_HEIGHTFIELD
PxHeightField* cook(PxPhysics& sdk,PxU32 kind)
{
    // Two large triangles, then a rectangular grid with alternating diagonals.
    const PxU32 rows=kind<6 ? 2 : 13,cols=kind<6 ? 2 : 9;
    PxHeightFieldSample samples[13*9]={};
    for(PxU32 i=0;i<rows;++i) for(PxU32 j=0;j<cols;++j)
    {
        auto& sample=samples[i*cols+j];
#ifdef TEST_CORE_FIELD_RELIEF
        // Negative sloping samples above the core, then alternating ridges and valleys below it.
        sample.height=PxI16(kind<6 ? int(2*i+j)-4 : int((i+j)%3)-1);
#endif
        if((i+j)&1) sample.setTessFlag();
        if(i==6 && j==3) sample.materialIndex1=PxHeightFieldMaterial::eHOLE;
    }
    PxHeightFieldDesc d;
    d.nbRows=rows;
    d.nbColumns=cols;
    d.samples.data=samples;
    d.samples.stride=sizeof(PxHeightFieldSample);
    return PxCreateHeightField(d,sdk.getPhysicsInsertionCallback());
}
#else
PxTriangleMesh* cook(PxPhysics& sdk,PxU32 kind)
{
    PxArray<PxVec3> vertices;
    PxArray<PxU32> indices;
    const PxU32 n=kind<6 ? 1 : 12;
    if(!vertices.reserve((n+1)*(n+1)) || !indices.reserve(6*n*n)) return nullptr;
    const float step=kind<6 ? 8.f : .25f;
    for(PxU32 y=0;y<=n;y++) for(PxU32 z=0;z<=n;z++)
    {
        float u=(float(y)-.5f*n)*step,v=(float(z)-.5f*n)*step;
        vertices.pushBack(PxVec3(0,u,v));
        if(y<n && z<n)
        {
            const PxU32 a=y*(n+1)+z,b=a+n+1;
            for(auto index:{a,b,a+1,b,b+1,a+1}) indices.pushBack(index);
        }
    }
    PxTriangleMeshDesc desc;
    desc.points.data=vertices.begin();
    desc.points.stride=sizeof(PxVec3);
    desc.points.count=vertices.size();
    desc.triangles.data=indices.begin();
    desc.triangles.stride=3*sizeof(PxU32);
    desc.triangles.count=indices.size()/3;
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    return PxCreateTriangleMesh(params,desc,sdk.getPhysicsInsertionCallback());
}

#endif

PxConvexCoreGeometry geometry(PxU32 kind)
{
    constexpr float m=.0625f;
    switch(kind%6)
    {
        case 0: return {PxConvexCore::Point(),.3125f};
        case 1: return {PxConvexCore::Segment(.5f),m};
        case 2: return {PxConvexCore::Box(.5f,.375f,.25f),m};
        case 3: return {PxConvexCore::Ellipsoid(.25f,.1875f,.125f),m};
        case 4: return {PxConvexCore::Cylinder(.5f,.1875f),m};
        default: return {PxConvexCore::Cone(.5f,.1875f),m};
    }
}

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    PxU32 kind=mode%16;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.filterShader=filter;
    desc.simulationEventCallback=&w;
#ifdef TEST_CORE_HEIGHTFIELD
#ifdef TEST_CORE_FIELD_RELIEF
    const float side=kind<6 ? -1.f : 1.f;
    const float lift=.03125f;
#else
    const float side=1.f,lift=0.f;
#endif
    desc.gravity=PxVec3(0,-9.8125f*side,0);
#else
    desc.gravity=PxVec3(-9.8125f,0,0);
#endif
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode<16?PxSolverType::ePGS:PxSolverType::eTGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
    if(!w.scene) return false;
    w.material=sdk.createMaterial(.375f,.25f,0);
#ifdef TEST_CORE_HEIGHTFIELD
    w.terrain=sdk.createRigidStatic(PxTransform(kind<6 ? PxVec3(-4,lift,-4) : PxVec3(-1.5f,0,-1.5f)));
    w.mesh=cook(sdk,kind);
    if(!w.mesh) return false;
    const PxHeightFieldGeometry terrain(w.mesh,PxMeshGeometryFlags(),.015625f,kind<6 ? 8.f : .25f,kind<6 ? 8.f : .375f);
    const float height=kind%6==0 ? .3125f : kind%6==1 ? .0625f : .25f;
    const PxTransform pose(PxVec3(kind<6 ? .75f : .09375f,side*(height-.00390625f),.03125f));
#else
    w.terrain=sdk.createRigidStatic(PxTransform(PxIdentity));
    w.mesh=cook(sdk,kind);
    if(!w.mesh || !w.mesh->getNbTriangles()) return false;
    const PxTransform pose(PxVec3(.30859375f,kind<6 ? .75f : .09375f,.03125f));
    const PxTriangleMeshGeometry terrain(w.mesh);
#endif
    w.actor=sdk.createRigidDynamic(pose);
    if(!w.actor || !w.terrain || !w.material ||
       !PxRigidActorExt::createExclusiveShape(*w.actor,geometry(kind),*w.material) ||
       !PxRigidActorExt::createExclusiveShape(*w.terrain,terrain,*w.material)) return false;
    w.actor->setMass(1.5f);
    w.actor->setMassSpaceInertiaTensor(PxVec3(.25f,.3125f,.375f));
#ifdef TEST_CORE_HEIGHTFIELD
    w.actor->setLinearVelocity(PxVec3(.125f,-.25f*side,.0625f));
#else
    w.actor->setLinearVelocity(PxVec3(-.25f,.125f,.0625f));
#endif
    w.scene->addActor(*w.terrain);
    w.scene->addActor(*w.actor);
#ifdef TEST_CORE_MESH_MIXED
    // Exercise the SDF prefix and the core dispatches in one submission.
#ifdef TEST_CORE_HEIGHTFIELD
    // Rounded point on the other side of the SDF mesh uses CoreMesh.
    w.sphere=sdk.createRigidDynamic(PxTransform(PxVec3(-1.30859375f,8,.125f)));
    const auto round=geometry(0);
#else
    // The ordinary sphere-triangle path also has a face-index stream.
    w.sphere=sdk.createRigidDynamic(PxTransform(PxVec3(.24609375f,-.75f,.125f)));
    const PxSphereGeometry round(.25f);
#endif
    w.base=sdk.createRigidStatic(PxTransform(PxVec3(0,8,0)));
    w.field=sdk.createRigidDynamic(PxTransform(PxVec3(1.99609375f,8,0)));
    w.box=scenesdf::cook(0,false,sdk.getPhysicsInsertionCallback());
    if(!w.sphere || !w.base || !w.field || !w.box ||
       !PxRigidActorExt::createExclusiveShape(*w.sphere,round,*w.material) ||
       !PxRigidActorExt::createExclusiveShape(*w.base,PxTriangleMeshGeometry(w.box),*w.material) ||
       !PxRigidActorExt::createExclusiveShape(*w.field,PxTriangleMeshGeometry(w.box),*w.material)) return false;
    w.scene->addActor(*w.base);
    w.scene->addActor(*w.field);
    w.scene->addActor(*w.sphere);
#endif
    for(PxU32 frame=0;frame<4;++frame)
    {
#ifdef TEST_CORE_MESH_MIXED
        for(auto& item:w.other) item=PxVec4(0.f);
#endif
        w.events=w.count=0;
        for(auto& row:w.points) for(auto& point:row) point=PxVec4(0.f);
        w.scene->simulate(1.f/64.f);
        PxU32 error=0;
        if(!w.scene->fetchResults(true,&error) || error || !w.valid) return false;
        const PxTransform t=w.actor->getGlobalPose();
        const PxVec4 body[]={PxVec4(t.p,float(w.count)),PxVec4(t.q.x,t.q.y,t.q.z,t.q.w),
            PxVec4(w.actor->getLinearVelocity(),float(w.events)),PxVec4(w.actor->getAngularVelocity(),0)};
        for(auto& row:w.points) if(!trace.compare(row,3,frame,"contacts")) return false;
        if(!trace.compare(body,4,frame,"body")) return false;
#ifdef TEST_CORE_MESH_MIXED
        if(frame==0 && (w.other[0].x==0 || w.other[1].x==0)) return false;
        const PxVec4 state[]={PxVec4(w.sphere->getGlobalPose().p,0),PxVec4(w.sphere->getLinearVelocity(),0),
            PxVec4(w.field->getGlobalPose().p,0),PxVec4(w.field->getLinearVelocity(),0)};
        if(!trace.compare(w.other,2,frame,"mixed contacts") || !trace.compare(state,4,frame,"mixed state")) return false;
#endif
    }
    return w.found;
}
}

int main(int argc,char** argv)
{
#ifdef TEST_CORE_MESH_MIXED
    const PxU32 modes[]={0,8,16,24};
#else
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,10,11,16,17,18,19,20,21,22,23,24,25,26,27};
#endif
#if defined(TEST_CORE_MESH_SDF_DIAGNOSTIC)
    // Keep all SDF points in a separate file. The public scene trace remains unchanged.
    if(argc<3 || fopen_s(&details,argv[2],"wbx")!=0) return 1;
    for(int i=2;i<argc;++i) argv[i]=argv[i+1];
    const int rc=sceneTraceMain(argc-1,argv,"Convex core with SDF diagnostics",modes,run);
    return std::fclose(details)==0 ? rc : 1;
#elif defined(TEST_CORE_HEIGHTFIELD)
    return sceneTraceMain(argc,argv,"Convex core vs heightfield",modes,run);
#else
    return sceneTraceMain(argc,argv,"Convex core vs mesh",modes,run);
#endif
}
