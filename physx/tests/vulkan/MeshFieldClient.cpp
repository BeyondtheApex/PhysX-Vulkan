// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#include "SDFCook.h"
#include <atomic>

namespace {
std::atomic<bool> filtered{false};

PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                     PxPairFlags& flags,const void*,PxU32)
{
    if((a.word0|b.word0)==3) filtered.store(true);
    flags=PxPairFlag::eCONTACT_DEFAULT|PxPairFlag::eNOTIFY_TOUCH_FOUND|
          PxPairFlag::eNOTIFY_TOUCH_PERSISTS|PxPairFlag::eNOTIFY_CONTACT_POINTS;
    return PxFilterFlags();
}

struct Fixture final : PxSimulationEventCallback
{
    PxScene* scene=nullptr;
    PxRigidStatic* ground=nullptr;
    PxRigidDynamic *mesh=nullptr,*probe=nullptr;
    PxMaterial* material=nullptr;
    PxHeightField* field=nullptr;
    PxTriangleMesh* surface=nullptr;
    PxU32 touches=0,unexpected=0;
    ~Fixture()
    {
        PX_RELEASE(probe);
        PX_RELEASE(mesh);
        PX_RELEASE(ground);
        PX_RELEASE(scene);
        PX_RELEASE(field);
        PX_RELEASE(surface);
        PX_RELEASE(material);
    }

    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,const PxU32) override {}
    void onContact(const PxContactPairHeader& h,const PxContactPair* contacts,PxU32 count) override
    {
        if(h.actors[0]==mesh || h.actors[1]==mesh) ++unexpected;
        else for(PxU32 i=0;i<count;++i) touches+=contacts[i].contactCount;
    }
    bool attach(PxPhysics& sdk,PxRigidActor& body,const PxGeometry& shape,PxU32 id)
    {
        auto* created=sdk.createShape(shape,*material,true);
        if(!created) return false;
        created->setSimulationFilterData(PxFilterData(id,0,0,0));
        const bool ok=body.attachShape(*created);
        created->release();
        return ok;
    }
};

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    Fixture w;
    PxSceneDesc d(sdk.getTolerancesScale());
    d.cpuDispatcher=&cpu;
    d.filterShader=filter;
    d.simulationEventCallback=&w;
    d.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    d.cudaContextManager=&ctx;
    w.scene=sdk.createScene(d);
#else
    w.scene=PxCreateVulkanScene(sdk,d,ctx);
#endif
    if(!w.scene) return false;
    PxHeightFieldSample samples[8*8]={};
    PxHeightFieldDesc desc;
    desc.nbColumns=desc.nbRows=8;
    desc.samples.data=samples;
    desc.samples.stride=sizeof(PxHeightFieldSample);
    auto& insert=sdk.getPhysicsInsertionCallback();
    w.field=PxCreateHeightField(desc,insert);
    w.surface=scenesdf::cook((mode&2)?1:0,false,insert);
    w.material=sdk.createMaterial(.5f,.5f,0.f);
    w.ground=sdk.createRigidStatic(PxTransform(PxIdentity));
    w.mesh=sdk.createRigidDynamic(PxTransform(1.5f,.625f,3.5f));
    if(!w.field || !w.surface || !w.material || !w.ground || !w.mesh ||
       !w.attach(sdk,*w.ground,PxHeightFieldGeometry(w.field),1) ||
       !w.attach(sdk,*w.mesh,PxTriangleMeshGeometry(w.surface),2)) return false;
    w.mesh->setLinearVelocity(PxVec3(0,-.25f,0));
    filtered.store(false);
    if(mode&2)
    {
        // A penetrating sphere on the same field must still generate
        // contacts while the SDF triangle mesh passes through the field.
        w.probe=sdk.createRigidDynamic(PxTransform(5.5f,.4375f,3.5f));
        if(!w.probe || !w.attach(sdk,*w.probe,PxSphereGeometry(.5f),4) || !w.scene->addActor(*w.probe))
            return false;
    }
    if(mode&1)
    {
        if(!w.scene->addActor(*w.mesh) || !w.scene->addActor(*w.ground)) return false;
    }
    else if(!w.scene->addActor(*w.ground) || !w.scene->addActor(*w.mesh)) return false;

    for(PxU32 k=0;k<16;++k)
    {
        w.scene->simulate(1.f/64);
        PxU32 error=0;
        if(!w.scene->fetchResults(true,&error) || error) return false;
        const auto pos=w.mesh->getGlobalPose();
        const PxVec4 state[]={PxVec4(pos.p,0),PxVec4(pos.q.x,pos.q.y,pos.q.z,pos.q.w),
            PxVec4(w.mesh->getLinearVelocity(),0),PxVec4(w.mesh->getAngularVelocity(),0),
            PxVec4(w.probe?w.probe->getGlobalPose().p:PxVec3(0),float(w.touches)),
            PxVec4(w.probe?w.probe->getLinearVelocity():PxVec3(0),float(w.unexpected))};
        if(!trace.compare(state,6,k,"mesh-heightfield")) return false;
        if(pos.p.y!=.625f-float(k+1)/256 || w.unexpected) return false;
    }
    return filtered.load() && (!w.probe || w.touches>0);
}
}

int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3};
    return sceneTraceMain(argc,argv,"Mesh heightfield",modes,run);
}
