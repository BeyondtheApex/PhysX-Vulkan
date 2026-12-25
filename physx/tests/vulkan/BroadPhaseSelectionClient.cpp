// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#ifndef TEST_CUDA
#include "RegressionAllocation.h"
#include <PxVulkanDirectGPUAPI.h>
#include <cstring>
#endif

namespace {
struct World final : PxSimulationEventCallback
{
    PxScene* scene=nullptr;
    PxMaterial* material=nullptr;
    PxRigidDynamic* body=nullptr;
    PxRigidStatic* floor=nullptr;
    PxU32 found=0,lost=0;
    ~World()
    {
        PX_RELEASE(scene);
        PX_RELEASE(body);
        PX_RELEASE(floor);
        PX_RELEASE(material);
    }
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,const PxU32) override {}
    void onContact(const PxContactPairHeader&,const PxContactPair* pairs,PxU32 count) override
    {
        for(PxU32 i=0;i<count;++i)
        {
            if(pairs[i].events&PxPairFlag::eNOTIFY_TOUCH_FOUND) ++found;
            if(pairs[i].events&PxPairFlag::eNOTIFY_TOUCH_LOST) ++lost;
        }
    }
};
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT|PxPairFlag::eNOTIFY_TOUCH_FOUND|PxPairFlag::eNOTIFY_TOUCH_LOST;
    return PxFilterFlag::eDEFAULT;
}

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    using BP=PxBroadPhaseType;
    const BP::Enum algorithms[]={BP::eSAP,BP::eMBP,BP::eABP,BP::ePABP,BP::eGPU};
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.gravity=PxVec3(0,-8,0);
    desc.filterShader=filter;
    desc.simulationEventCallback=&w;
    desc.broadPhaseType=algorithms[mode/4];
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_BODY_ACCELERATIONS;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    const auto d=PxGetVulkanDevice(ctx);
    RegressionAllocation ids,output;
    if(!ids.init(d,sizeof(PxU32),true) || !output.init(d,64,true)) return false;
    PxVulkanRigidRead r;
    r.indices=ids.buffer;
    r.indexBytes=sizeof(PxU32);
    r.count=1;
    r.data=output.buffer;
    r.dataBytes=64;
    r.offsets[PxRigidDynamicGPUAPIReadType::eLINEAR_VELOCITY]=0;
    r.offsets[PxRigidDynamicGPUAPIReadType::eANGULAR_VELOCITY]=16;
#endif
    if(!w.scene || w.scene->getBroadPhaseType()!=desc.broadPhaseType ||
       !(w.scene->getFlags()&PxSceneFlag::eENABLE_GPU_DYNAMICS)) return false;
    if(desc.broadPhaseType==BP::eMBP)
    {
        PxBroadPhaseRegion region={PxBounds3(PxVec3(-32.f),PxVec3(32.f)),nullptr};
        if(w.scene->addBroadPhaseRegion(region)==PX_MAX_U32 || w.scene->getNbBroadPhaseRegions()!=1) return false;
    }
    w.floor=sdk.createRigidStatic(PxTransform(PxVec3(0,-.125f,0)));
    w.body=sdk.createRigidDynamic(PxTransform(PxVec3(0,.25f,0)));
    w.material=sdk.createMaterial(.25f,.125f,0);
    if(!w.floor || !w.body || !w.material) return false;
    PxBoxGeometry box(.125f,.125f,.125f);
    PxSphereGeometry ball(.125f);
    const PxGeometry* shape=(mode&2)?static_cast<PxGeometry*>(&box):static_cast<PxGeometry*>(&ball);
    if(!PxRigidActorExt::createExclusiveShape(*w.floor,PxBoxGeometry(4,.125f,4),*w.material) ||
       !PxRigidActorExt::createExclusiveShape(*w.body,*shape,*w.material)) return false;
    w.body->setLinearVelocity(PxVec3(.125f,-2,0));
    if(!w.scene->addActor(*w.floor) || !w.scene->addActor(*w.body)) return false;
#ifndef TEST_CUDA
    PxSimulationStatistics stats;
    stats.gpuMemHeapDeformableVolumes=1;
    const auto& peak=stats.gpuDynamicsMemoryConfigStatistics;
    w.scene->getSimulationStatistics(stats);
    if(stats.gpuMemHeapDeformableVolumes || peak.rigidContactCount || peak.rigidPatchCount || peak.foundLostPairs)
        return false;
#endif
    for(PxU32 f=0;f<32;++f)
    {
        if(f==12) w.scene->removeActor(*w.floor);
        if(f==16 && !w.scene->addActor(*w.floor)) return false;
        if(f==24) w.body->addForce(PxVec3(0,2,0),PxForceMode::eVELOCITY_CHANGE);
        PxU32 error=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&error) || error) return false;
        const auto pose=w.body->getGlobalPose();
        const PxVec4 sample[]={PxVec4(pose.p,w.body->getWakeCounter()),PxVec4(pose.q.x,pose.q.y,pose.q.z,pose.q.w),
            PxVec4(w.body->getLinearVelocity(),float(w.found)),PxVec4(w.body->getAngularVelocity(),float(w.lost)),
            PxVec4(w.body->getLinearAcceleration(),float(w.body->isSleeping())),PxVec4(w.body->getAngularAcceleration(),0)};
#ifndef TEST_CUDA
        // The statistics API specifies scene lifetime maxima. Exercise
        // contact removal and reinsertion without changing the CUDA trace.
        const auto previous=peak;
        w.scene->getSimulationStatistics(stats);
        if(previous.rigidContactCount>peak.rigidContactCount || previous.rigidPatchCount>peak.rigidPatchCount ||
           previous.foundLostPairs>peak.foundLostPairs) return false;
        if(f==31 && (peak.rigidContactCount!=((mode&2)?4u:1u) || peak.rigidPatchCount!=1 ||
           peak.foundLostPairs!=PxU32(desc.broadPhaseType==BP::eGPU))) return false;
        const PxU32 id=w.body->getGPUIndex();
        std::memcpy(ids.mapped,&id,sizeof(id));
        if(!PxGetVulkanRigidDynamicData(*w.scene,ctx,r) ||
           std::memcmp(output.mapped,&sample[2],sizeof(PxVec3)) ||
           std::memcmp(static_cast<const char*>(output.mapped)+16,&sample[3],sizeof(PxVec3))) return false;
#endif
        if(!trace.compare(sample,6,f,"rigid")) return false;
    }
    return w.found>=2 && w.lost>=1 && w.body->getGlobalPose().p.y>.15f;
}
}
int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19};
    return sceneTraceMain(argc,argv,"Broad phase selection",modes,run);
}
