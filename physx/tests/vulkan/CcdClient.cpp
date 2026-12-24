// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"

namespace {
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void* data,PxU32 bytes)
{
    if(bytes!=4) return PxFilterFlag::eKILL;
    PxU32 mode=*static_cast<const PxU32*>(data);
    flags=PxPairFlag::eSOLVE_CONTACT|PxPairFlag::eNOTIFY_TOUCH_FOUND|PxPairFlag::eNOTIFY_TOUCH_LOST;
    if(!(mode&2)) flags|=PxPairFlag::eDETECT_DISCRETE_CONTACT;
    if(!(mode&128)) flags|=PxPairFlag::eDETECT_CCD_CONTACT|PxPairFlag::eNOTIFY_TOUCH_CCD;
    if(mode&64) flags|=PxPairFlag::eMODIFY_CONTACTS;
    return PxFilterFlag::eDEFAULT;
}

struct World final : PxSimulationEventCallback,PxCCDContactModifyCallback
{
    PxScene* scene=nullptr;
    PxRigidDynamic* shot=nullptr;
    PxRigidActor* target=nullptr;
    PxRigidStatic* rear=nullptr;
    PxAggregate* group=nullptr;
    PxMaterial* material=nullptr;
    PxU32 found=0,lost=0,ccd=0,edits=0;
    float sweepEnd=0;
    ~World()
    {
        PX_RELEASE(scene);
        PX_RELEASE(group);
        PX_RELEASE(rear);
        PX_RELEASE(shot);
        PX_RELEASE(target);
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
            if(pairs[i].events&PxPairFlag::eNOTIFY_TOUCH_CCD) ++ccd;
        }
    }
    void onCCDContactModify(PxContactModifyPair* const pairs,PxU32 count) override
    {
        for(PxU32 i=0;i<count;++i)
        {
            auto& c=pairs[i].contacts;
            sweepEnd=pairs[i].transform[pairs[i].actor[0]==shot?0:1].p.x;
            for(PxU32 j=0;j<c.size();++j)
            {
#ifndef TEST_CCD_RESIDENT
                c.setRestitution(j,.75f);
#endif
                ++edits;
            }
        }
    }
};

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=filter;
    desc.filterShaderData=&mode;
    desc.filterShaderDataSize=sizeof(mode);
    desc.simulationEventCallback=&w;
    if(mode&64) desc.ccdContactModifyCallback=&w;
    desc.gravity=PxVec3(PxZero);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_CCD;
    desc.ccdMaxPasses=mode&8?3:1;
    if(mode&8192) desc.flags|=PxSceneFlag::eDISABLE_CCD_RESWEEP;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
    w.material=sdk.createMaterial(0.f,0.f,mode&256?0.f:.25f);
    w.shot=sdk.createRigidDynamic(PxTransform(PxVec3(-2,0,0)));
    auto* mobile=mode&4?sdk.createRigidDynamic(PxTransform(PxIdentity)):nullptr;
    if(mode&4) w.target=mobile;
    else w.target=sdk.createRigidStatic(PxTransform(PxIdentity));
    if(!w.scene || !w.material || !w.shot || !w.target) return false;
    PxSphereGeometry sphere(.125f);
    PxCapsuleGeometry capsule(.125f,.125f);
    PxBoxGeometry box(.125f,.125f,.125f);
    const PxGeometry* geo=&sphere;
    if(mode&16) geo=&capsule;
    if(mode&32) geo=&box;
    if(!PxRigidActorExt::createExclusiveShape(*w.shot,*geo,*w.material) ||
       !PxRigidActorExt::createExclusiveShape(*w.target,PxBoxGeometry(.0625f,3,3),*w.material)) return false;
    w.shot->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD,true);
    w.shot->setLinearVelocity(PxVec3(384,0,0));
    if(mobile) { mobile->setMass(4); mobile->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD,true); }
    if(mode&2048) w.target->setGlobalPose(PxTransform(PxQuat(.125f,PxVec3(0,0,1))));
    if(mode&4096) mobile->setLinearVelocity(PxVec3(-64,0,0));
    if(mode&1024)
    {
        w.group=sdk.createAggregate(2,2,PxGetAggregateFilterHint(PxAggregateType::eGENERIC,true));
        if(!w.group || !w.group->addActor(*w.shot) || !w.group->addActor(*w.target) ||
           !w.scene->addAggregate(*w.group)) return false;
    }
    else if(!w.scene->addActor(*w.target) || !w.scene->addActor(*w.shot)) return false;
    if(mode&512)
    {
        w.rear=sdk.createRigidStatic(PxTransform(PxVec3(-3,0,0)));
        if(!w.rear || !PxRigidActorExt::createExclusiveShape(*w.rear,PxBoxGeometry(.0625f,3,3),*w.material) ||
           !w.scene->addActor(*w.rear)) return false;
    }
    for(PxU32 f=0;f<8;++f)
    {
        // Identity writes isolate dirty-state publication after multi-pass CCD.
        if(f && (mode&16384)) w.shot->setGlobalPose(w.shot->getGlobalPose(),false);
        if(f && (mode&32768)) w.shot->setLinearVelocity(w.shot->getLinearVelocity(),false);
        w.sweepEnd=0;
        if(f==3 && (mode&256)) w.shot->setLinearVelocity(PxVec3(2,0,0));
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status) return false;
        PxVec4 sample[9];
        const PxRigidActor* actors[]={w.shot,w.target};
        for(PxU32 i=0;i<2;++i)
        {
            auto pose=actors[i]->getGlobalPose();
            auto* rigid=i?mobile:w.shot;
            sample[4*i]=PxVec4(pose.p,rigid?rigid->getWakeCounter():0.f);
            sample[4*i+1]=PxVec4(pose.q.x,pose.q.y,pose.q.z,pose.q.w);
            sample[4*i+2]=PxVec4(rigid?rigid->getLinearVelocity():PxVec3(0.f),0.f);
            sample[4*i+3]=PxVec4(rigid?rigid->getAngularVelocity():PxVec3(0.f),0.f);
        }
        sample[8]=PxVec4(float(w.found),float(w.lost),float(w.ccd),float(w.edits));
        if(!f)
        {
            std::printf("Mode %u first x %.9g vx %.9g target %.9g found %u ccd %u edits %u\n",
                        mode,sample[0].x,sample[2].x,sample[4].x,w.found,w.ccd,w.edits);
            if((mode&128)?sample[0].x<3.f:sample[0].x>=sample[4].x) return false;
            if((mode&64) && !w.edits) return false;
            if((mode&512) && (w.edits<2 || sample[2].x<=0)) return false;
        }
        if(!trace.compare(sample,9,f,"state")) return false;
#ifdef TEST_CCD_RESIDENT
        const PxVec4 swept(w.sweepEnd,0.f,0.f,0.f);
        if(!trace.compare(&swept,1,f,"sweep")) return false;
        if(f<3) std::printf("Resident %u frame %u x %.9g vx %.9g end %.9g hits %u\n",
                           mode,f,sample[0].x,sample[2].x,w.sweepEnd,w.edits);
#ifndef TEST_CUDA
        // With no external forces the stopped sphere cannot sweep again.
        if(f<3 && (w.edits!=1 || std::abs(sample[2].x)>1e-6f || std::abs(sample[0].x+.1875f)>1e-6f))
            return false;
#endif
#endif
    }
#if defined(TEST_CCD_RESIDENT) && !defined(TEST_CUDA)
    if(mode==328 || mode==329)
    {
        for(PxU32 pass=0;pass<4;++pass)
        {
            const PxU32 old=w.edits;
            PX_RELEASE(w.shot);
            w.shot=sdk.createRigidDynamic(PxTransform(PxVec3(-2,0,0)));
            if(!w.shot || !PxRigidActorExt::createExclusiveShape(*w.shot,sphere,*w.material)) return false;
            w.shot->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD,true);
            w.shot->setLinearVelocity(PxVec3(384,0,0));
            PxU32 status=0;
            if(!w.scene->addActor(*w.shot) || !w.scene->simulate(1.f/64.f) ||
               !w.scene->fetchResults(true,&status) || status || w.edits!=old+1 ||
               std::abs(w.shot->getGlobalPose().p.x+.1875f)>1e-6f ||
               std::abs(w.shot->getLinearVelocity().x)>1e-6f) return false;
        }
        std::printf("CCD stopped sweep lifetime passed mode %u\n",mode);
    }
#endif
    return true;
}
}
int main(int argc,char** argv)
{
#ifdef TEST_CCD_RESIDENT
    const PxU32 modes[]={320,321,328,329,330,331,16712,16713,33096,33097,49480,49481};
    return sceneTraceMain(argc,argv,"CCDResident",modes,run);
#elif defined(TEST_CCD_EXTENDED)
    const PxU32 modes[]={256,257,258,259,264,265,584,585,1024,1025,1028,1029,1032,1033,2048,2049,
                         2056,2057,4100,4101,4108,4109,8200,8201};
    return sceneTraceMain(argc,argv,"CCDExtended",modes,run);
#else
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,12,13,16,17,20,21,32,33,36,37,64,65,72,73,128,129};
    return sceneTraceMain(argc,argv,"CCD",modes,run);
#endif
}
