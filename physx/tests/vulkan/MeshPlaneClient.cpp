// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#include "SDFCook.h"

namespace {
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT|PxPairFlag::eNOTIFY_TOUCH_FOUND|PxPairFlag::eNOTIFY_TOUCH_PERSISTS|
          PxPairFlag::eNOTIFY_TOUCH_LOST|PxPairFlag::eNOTIFY_CONTACT_POINTS;
#ifdef TEST_MESH_PLANE_CONTACTS
    flags.clear(PxPairFlag::eSOLVE_CONTACT);
#endif
    return PxFilterFlag::eDEFAULT;
}

struct World final : PxSimulationEventCallback
{
    PxScene* scene=nullptr;
    PxRigidDynamic* body=nullptr;
    PxRigidStatic* plane=nullptr;
    PxMaterial* material=nullptr;
    PxTriangleMesh* mesh=nullptr;
    PxVec4 contacts[12];
    PxU32 found=0,lost=0,persist=0,count=0;
    bool valid=true;
    ~World()
    {
        PX_RELEASE(scene);
        PX_RELEASE(plane);
        PX_RELEASE(body);
        PX_RELEASE(material);
        PX_RELEASE(mesh);
    }
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,const PxU32) override {}
    void onContact(const PxContactPairHeader& h,const PxContactPair* pairs,PxU32 n) override
    {
        for(PxU32 i=0;i<n;i++)
        {
            const auto& pair=pairs[i];
            if(pair.events&PxPairFlag::eNOTIFY_TOUCH_FOUND) ++found;
            if(pair.events&PxPairFlag::eNOTIFY_TOUCH_PERSISTS) ++persist;
            if(pair.events&PxPairFlag::eNOTIFY_TOUCH_LOST) { ++lost; continue; }
            PxContactPairPoint pts[6];
            if(count || pair.contactCount>6 || !pair.contactCount ||
               pair.extractContacts(pts,6)!=pair.contactCount) { valid=false; return; }
            count=pair.contactCount;
            for(PxU32 j=0;j<count;++j)
            {
                contacts[2*j]=PxVec4(pts[j].position,pts[j].separation);
                contacts[2*j+1]=PxVec4(h.actors[0]==body?pts[j].normal:-pts[j].normal,pts[j].impulse.magnitude());
            }
        }
    }
};

#ifdef TEST_MESH_PLANE_BATCH
// A closed prism whose two rims straddle the 1024 vertex reduction boundary.
PxTriangleMesh* cookPrism(PxPhysics& sdk,PxU32 segments)
{
    PxArray<PxVec3> points;
    PxArray<PxU32> faces;
    if(!points.reserve(segments*2+2) || !faces.reserve(segments*12)) return nullptr;
    for(PxU32 i=0;i<segments;++i)
    {
        const float angle=PxTwoPi*float(i)/float(segments);
        const float y=.75f*PxCos(angle),z=.5f*PxSin(angle);
        points.pushBack(PxVec3(-1.f,y,z));
        points.pushBack(PxVec3(1.f,y,z));
        const PxU32 j=2*i,k=2*((i+1)%segments),l=2*segments;
        for(PxU32 a:{j,k,k+1,j,k+1,j+1,l,k,j,l+1,j+1,k+1}) faces.pushBack(a);
    }
    points.pushBack(PxVec3(-1.f,0,0));
    points.pushBack(PxVec3(1.f,0,0));
    PxSDFDesc sdf;
    sdf.spacing=.125f;
    PxTriangleMeshDesc desc;
    desc.points.data=points.begin();
    desc.points.stride=sizeof(PxVec3);
    desc.points.count=points.size();
    desc.triangles.data=faces.begin();
    desc.triangles.stride=3*sizeof(PxU32);
    desc.triangles.count=faces.size()/3;
    desc.sdfDesc=&sdf;
    PxCookingParams params{PxTolerancesScale()};
    params.buildGPUData=true;
    return PxCreateTriangleMesh(params,desc,sdk.getPhysicsInsertionCallback());
}
#endif
bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    const PxQuat rotation(mode&4?.43f:0.f,PxVec3(0,0,1));
    const PxVec3 normal=rotation.getBasisVector0();
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=filter;
    desc.simulationEventCallback=&w;
    desc.gravity=-normal*9.81f;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
#ifdef TEST_MESH_PLANE_AVERAGE
    desc.flags|=PxSceneFlag::eENABLE_AVERAGE_POINT;
#endif
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
#ifdef TEST_MESH_PLANE_BATCH
    w.mesh=cookPrism(sdk,mode&64?576u:48u);
    if(!w.mesh || w.mesh->getNbVertices()!=(mode&64?1154u:98u)) return false;
#else
    w.mesh=scenesdf::cook(mode&2?2:0,!!(mode&8),sdk.getPhysicsInsertionCallback());
#endif
    w.material=sdk.createMaterial(.5f,.375f,0.f);
    const PxMeshScale scale(mode&16?PxVec3(.5f,.75f,1.25f):PxVec3(1.f));
    const float height=(mode&8?1.138f:1.f)*scale.scale.x-(mode&32?2.25f:.0078125f);
    w.body=sdk.createRigidDynamic(PxTransform(normal*height,rotation));
    w.plane=sdk.createRigidStatic(PxTransform(rotation));
    if(!w.scene || !w.mesh || !w.material || !w.body || !w.plane ||
       !PxRigidActorExt::createExclusiveShape(*w.body,PxTriangleMeshGeometry(w.mesh,scale),*w.material) ||
       !PxRigidActorExt::createExclusiveShape(*w.plane,PxPlaneGeometry(),*w.material)) return false;
    if(mode&2) { if(!w.scene->addActor(*w.body) || !w.scene->addActor(*w.plane)) return false; }
    else if(!w.scene->addActor(*w.plane) || !w.scene->addActor(*w.body)) return false;
    w.body->setLinearVelocity(rotation.rotate(PxVec3(-.25f,mode&2?.375f:0.f,0)));
    for(PxU32 f=0;f<12;++f)
    {
        if(f==7) w.body->setGlobalPose(PxTransform(normal*4.f,rotation));
        if(f==9) w.body->setGlobalPose(PxTransform(normal*height,rotation));
#ifdef TEST_MESH_PLANE_CONTACTS
        // Prescribe identical poses on both devices to isolate contact
        // generation, manifold refresh and reports from solver feedback.
        w.body->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);
        w.body->setLinearVelocity(PxVec3(0.f));
        const float gap=f==7 || f==8?4.f:height+float(f%4)/2048.f;
        const PxVec3 p=rotation.rotate(PxVec3(gap,float(f)/4096.f,0));
        w.body->setGlobalPose(PxTransform(p,rotation));
#endif
        for(auto& c:w.contacts) c=PxVec4(PxZero);
        w.count=0;
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status || !w.valid) return false;
        auto pose=w.body->getGlobalPose();
        PxVec4 state[]={PxVec4(pose.p,w.body->getWakeCounter()),PxVec4(pose.q.x,pose.q.y,pose.q.z,pose.q.w),
                        PxVec4(w.body->getLinearVelocity(),0),PxVec4(w.body->getAngularVelocity(),0),
                        PxVec4(float(w.found),float(w.persist),float(w.lost),float(w.count))};
        if(!f)
        {
            std::printf("Mode %u first count %u p %.8g %.8g %.8g depth %.9g nx %.9g impulse %.9g\n",
                mode,w.count,w.contacts[0].x,w.contacts[0].y,w.contacts[0].z,w.contacts[0].w,w.contacts[1].x,w.contacts[1].w);
            if(!w.count) return false;
        }
        if(!trace.compare(w.contacts,12,f,"contacts") || !trace.compare(state,5,f,"body")) return false;
    }
    return true;
}
}
int main(int argc,char** argv)
{
#ifdef TEST_MESH_PLANE_BATCH
    const PxU32 modes[]={0,1,4,5,64,65,68,69};
#ifdef TEST_MESH_PLANE_CONTACTS
    return sceneTraceMain(argc,argv,"MeshPlaneContacts",modes,run);
#else
    return sceneTraceMain(argc,argv,"MeshPlaneBatch",modes,run);
#endif
#else
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,10,11,16,17,18,19,20,21,32,33};
#ifdef TEST_MESH_PLANE_AVERAGE
    return sceneTraceMain(argc,argv,"MeshPlaneAverage",modes,run);
#else
    return sceneTraceMain(argc,argv,"MeshPlane",modes,run);
#endif
#endif
}
