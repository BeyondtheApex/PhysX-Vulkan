// SPDX-License-Identifier: Apache-2.0
#include "ArticulationDirect.h"
#include <PxArticulationTendonData.h>

namespace {
bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_BODY_ACCELERATIONS|PxSceneFlag::eDISABLE_SLEEPING;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.gravity=PxVec3(0,-2,0);
#ifdef TEST_CUDA
    desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
    desc.cudaContextManager=&gpu;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,gpu);
#endif
    w.tree=sdk.createArticulationReducedCoordinate();
    if(!w.scene || !w.tree) return false;
    const bool cable=bool(mode&2);
    const bool spring=!cable;
    const float second=mode&4?2.f:4.f;
    w.tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,true);
    auto* root=w.tree->createLink(nullptr,PxTransform(PxIdentity));
    auto* tip=root?w.tree->createLink(root,PxTransform(PxVec3(1,0,0))):nullptr;
    if(!tip) return false;
    for(auto* link:{root,tip})
    {
        link->setMass(2);
        link->setMassSpaceInertiaTensor(PxVec3(1,2,4));
        link->setLinearDamping(0);
        link->setAngularDamping(0);
    }
    auto* joint=tip->getInboundJoint();
    joint->setJointType(PxArticulationJointType::eREVOLUTE);
    joint->setMotion(PxArticulationAxis::eSWING2,PxArticulationMotion::eFREE);
    joint->setParentPose(PxTransform(PxVec3(1,0,0)));
    if(spring) for(PxU32 i=0;i<2;++i)
    {
        auto* f=w.tree->createFixedTendon();
        if(!f) return false;
        f->setStiffness(6.f+float(i));
        f->setDamping(.25f);
        f->setLimitStiffness(2);
        f->setLimitParameters({-.5f,.5f});
        f->setRestLength(.125f);
        auto* a=f->createTendonJoint(nullptr,PxArticulationAxis::eSWING2,1,1,root);
        if(!a || !f->createTendonJoint(a,PxArticulationAxis::eSWING2,i?second:2.f,i?1.f/second:.5f,tip)) return false;
    }
    if(cable) for(PxU32 i=0;i<2;++i)
    {
        auto* s=w.tree->createSpatialTendon();
        if(!s) return false;
        s->setStiffness(8.f+float(i));
        s->setDamping(.5f);
        s->setLimitStiffness(4);
        auto* a=s->createAttachment(nullptr,1,PxVec3(.125f,0,0),root);
        auto* b=a?s->createAttachment(a,i?second*.5f:1.f,PxVec3(.125f,.25f,0),tip):nullptr;
        if(!b) return false;
        b->setRestLength(1);
        b->setLimitParameters({.75f,1.25f});
    }
    auto step=[&](){return w.scene->simulate(1.f/64.f) && w.scene->fetchResults(true);};
    if(!w.scene->addArticulation(*w.tree) || !step()) return false;
    Direct api(*w.scene,gpu);
    if(!api.init(w.tree->getGPUIndex())) return false;
#ifdef TEST_CUDA
    const auto counts=w.scene->getDirectGPUAPI().getArticulationGPUAPIMaxCounts();
#else
    PxArticulationGPUAPIMaxCounts counts;
    if(!PxGetVulkanArticulationGPUAPIMaxCounts(*w.scene,counts)) return false;
#endif
    if(counts.maxFixedTendons!=2*PxU32(spring) || counts.maxSpatialTendons!=2*PxU32(cable) ||
       (spring && counts.maxFixedTendonJoints!=2) || (cable && counts.maxSpatialTendonAttachments!=2)) return false;
    // 0..7 leave the SDK seed unchanged. 8..15 explicitly set the same
    // two child arrays. 16..19 deliberately duplicate the first array.
    // Read only the motion so conflicting writes in the CUDA child-array
    // getter cannot influence this control.
    if(mode>=8)
    {
        const float value=mode>=16?2.f:second;
        Payload p={};
        if(cable)
        {
            PxGpuTendonAttachmentData a[4]={{PxVec3(.125f,0,0),0,1,0,0,0},
                {PxVec3(.125f,.25f,0),1,1,.75f,1.25f,0}};
            a[2]=a[0];
            a[3]=a[1];
            a[3].coefficient=.5f*value;
            std::memcpy(&p,a,sizeof(a));
            if(!api.invoke(p,Write::eSPATIAL_TENDON_ATTACHMENT)) return false;
        }
        else
        {
            PxGpuTendonJointCoefficientData j[4]={{1,1,PxArticulationAxis::eSWING2,0},
                {2,.5f,PxArticulationAxis::eSWING2,0}};
            j[2]=j[0];
            j[3]={value,1.f/value,PxArticulationAxis::eSWING2,0};
            std::memcpy(&p,j,sizeof(j));
            if(!api.invoke(p,Write::eFIXED_TENDON_JOINT)) return false;
        }
    }
    for(PxU32 frame=0;frame<4;frame++)
    {
        Payload pos={},vel={},acc={},load={};
        if((frame && !step()) || !api.invoke(pos,Read::eJOINT_POSITION) ||
           !api.invoke(vel,Read::eJOINT_VELOCITY) || !api.invoke(acc,Read::eJOINT_ACCELERATION) ||
           !api.invoke(load,Read::eLINK_INCOMING_JOINT_FORCE)) return false;
        const PxVec4 v(pos.data[0],vel.data[0],acc.data[0],load.data[11]);
        static PxVec4 controls[12][4];
        if(mode<12) controls[mode][frame]=v;
        if(mode>=8)
        {
            const auto& original=controls[mode<16?mode-8:mode-16][frame];
            const bool same=!std::memcmp(&v,&original,sizeof(v));
            if(frame==1)
                std::printf("mode=%u acceleration=%.9g unmodified=%.9g\n",mode,v.z,original.z);
#ifndef TEST_CUDA
            if(mode<16 && !same) return false;
            if(mode>=16 && frame==1 && same) return false;
#else
            if(mode>=16 && std::memcmp(&v,&controls[mode-8][frame],sizeof(v)))
                std::printf("mode=%u frame=%u differs from the re-applied pair\n",mode,frame);
            if(mode<16 && !same)
                std::printf("mode=%u frame=%u differs from the original pair\n",mode,frame);
#endif
        }
        if(!trace.compare(&v,1,frame,"motion")) return false;
    }
    return true;
}
}
int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19};
    return sceneTraceMain(argc,argv,"Tendon motion",modes,run);
}
