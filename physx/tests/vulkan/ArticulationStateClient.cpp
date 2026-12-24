// SPDX-License-Identifier: Apache-2.0
#include "ArticulationDirect.h"
#include <PxArticulationTendonData.h>

namespace {
// A frame contains only the public fields. Padding in the device structs
// is unspecified. Encode integer axes numerically before comparing them.
template<class T,size_t N>
bool arrays(Direct& api,Read::Enum input,Write::Enum output,T (&v)[N],bool write)
{
    static_assert(sizeof(v)<=sizeof(Payload));
    Payload p={};
    if(write)
    {
        std::memcpy(&p,v,sizeof(v));
        if(!api.invoke(p,output)) return false;
        p={};
    }
    if(!api.invoke(p,input)) return false;
    std::memcpy(v,&p,sizeof(v));
    return true;
}

bool transfer(Direct& api,Trace& trace,PxU32 frame,bool spring,bool cable)
{
    const bool write=frame==1 || frame==2;
    if(spring)
    {
        PxGpuFixedTendonData f[1]={};
        f[0].stiffness=frame==1?10.f:12.f;
        f[0].damping=.125f;
        f[0].limitStiffness=3;
        f[0].offset=.0625f;
        f[0].lowLimit=-.25f;
        f[0].highLimit=.5f;
        f[0].restLength=.1875f;
        PxGpuTendonJointCoefficientData j[2]={{1,1,PxArticulationAxis::eSWING2,0},
            {frame==1?4.f:1.f,frame==1?.25f:1.f,PxArticulationAxis::eSWING2,0}};
        if(!arrays(api,Read::eFIXED_TENDON,Write::eFIXED_TENDON,f,write) ||
           !arrays(api,Read::eFIXED_TENDON_JOINT,Write::eFIXED_TENDON_JOINT,j,write)) return false;
        PxVec4 values[]={PxVec4(f[0].stiffness,f[0].damping,f[0].limitStiffness,f[0].offset),
            PxVec4(f[0].lowLimit,f[0].highLimit,f[0].restLength,0),
            PxVec4(j[0].coefficient,j[0].recipCoefficient,float(j[0].axis),0),
            PxVec4(j[1].coefficient,j[1].recipCoefficient,float(j[1].axis),0)};
        if(!trace.compare(values,4,frame,"fixed tendon")) return false;
    }
    if(cable)
    {
        PxGpuSpatialTendonData s[1]={{10,.25f,2,frame==1?.125f:.0625f}};
        PxGpuTendonAttachmentData a[2]={{PxVec3(.125f,0,0),0,1,0,0,0},
            {PxVec3(.125f,.375f,0),frame==1?.75f:.875f,1.125f,.5f,1.5f,0}};
        if(!arrays(api,Read::eSPATIAL_TENDON,Write::eSPATIAL_TENDON,s,write) ||
           !arrays(api,Read::eSPATIAL_TENDON_ATTACHMENT,Write::eSPATIAL_TENDON_ATTACHMENT,a,write)) return false;
        PxVec4 values[]={PxVec4(s[0].stiffness,s[0].damping,s[0].limitStiffness,s[0].offset),
            PxVec4(a[0].relativeOffset,a[0].restLength),PxVec4(a[0].coefficient,a[0].lowLimit,a[0].highLimit,0),
            PxVec4(a[1].relativeOffset,a[1].restLength),PxVec4(a[1].coefficient,a[1].lowLimit,a[1].highLimit,0)};
        if(!trace.compare(values,5,frame,"spatial tendon")) return false;
    }
    return true;
}

bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    const bool driveMotion=bool(mode&32);
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_BODY_ACCELERATIONS|PxSceneFlag::eDISABLE_SLEEPING;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.gravity=PxVec3(0,-2,0);
#if defined(TEST_CUDA) || defined(TEST_DEVICE_MOTION)
    desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
#endif
#ifdef TEST_CUDA
    desc.cudaContextManager=&gpu;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,gpu);
#endif
    w.tree=sdk.createArticulationReducedCoordinate();
    if(!w.scene || !w.tree) return false;
    const bool fixed=bool(mode&2);
    const bool tendon=!driveMotion && mode>=8;
    const bool cable=tendon && mode>=12;
    const bool spring=tendon && (mode<12 || mode>=16);
    w.tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,fixed);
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
    const bool revolute=driveMotion?bool(mode&8):tendon;
    const auto axis=revolute?PxArticulationAxis::eSWING2:PxArticulationAxis::eY;
    joint->setJointType(revolute?PxArticulationJointType::eREVOLUTE:PxArticulationJointType::ePRISMATIC);
    joint->setMotion(axis,PxArticulationMotion::eFREE);
    joint->setParentPose(PxTransform(PxVec3(1,0,0)));
    if(driveMotion)
    {
        joint->setDriveParams(axis,PxArticulationDrive(8,1,10));
        joint->setDriveTarget(axis,.25f);
        joint->setJointVelocity(axis,.5f);
    }
    if(spring)
    {
        auto* f=w.tree->createFixedTendon();
        if(!f) return false;
        f->setStiffness(6);
        f->setDamping(.25f);
        f->setLimitStiffness(2);
        f->setLimitParameters({-.5f,.5f});
        f->setRestLength(.125f);
        auto* a=f->createTendonJoint(nullptr,PxArticulationAxis::eSWING2,1,1,root);
        if(!a || !f->createTendonJoint(a,PxArticulationAxis::eSWING2,2,.5f,tip)) return false;
    }
    if(cable)
    {
        auto* s=w.tree->createSpatialTendon();
        if(!s) return false;
        s->setStiffness(8);
        s->setDamping(.5f);
        s->setLimitStiffness(4);
        auto* a=s->createAttachment(nullptr,1,PxVec3(.125f,0,0),root);
        auto* b=a?s->createAttachment(a,1,PxVec3(.125f,.25f,0),tip):nullptr;
        if(!b) return false;
        b->setRestLength(1);
        b->setLimitParameters({.75f,1.25f});
    }
    auto step=[&](){return w.scene->simulate(1.f/64.f) && w.scene->fetchResults(true);};
    if(!w.scene->addArticulation(*w.tree) || !step()) return false;
    Direct api(*w.scene,gpu);
    if(!api.init(w.tree->getGPUIndex())) return false;
    if(tendon)
    {
#ifdef TEST_CUDA
        const auto counts=w.scene->getDirectGPUAPI().getArticulationGPUAPIMaxCounts();
#else
        PxArticulationGPUAPIMaxCounts counts;
        if(!PxGetVulkanArticulationGPUAPIMaxCounts(*w.scene,counts)) return false;
#endif
        if(counts.maxFixedTendons!=PxU32(spring) || counts.maxSpatialTendons!=PxU32(cable) ||
           (spring && counts.maxFixedTendonJoints!=2) || (cable && counts.maxSpatialTendonAttachments!=2)) return false;
    }
    for(PxU32 frame=0;frame<(driveMotion?7u:5u);++frame)
    {
        auto read=[&](auto type,PxU32 floats,const char* label)
        {
            Payload p={};
            if(!api.invoke(p,type)) return false;
            PxVec4 v[16];
            std::memcpy(v,p.data,sizeof(v));
            return trace.compare(v,(floats+3)/4,frame,label);
        };
        if(driveMotion)
        {
            // Let the solver carry the drive through every step, including
            // a change of mass frame. No Direct writes or inverse dynamics.
            if((mode&4) && frame==2)
                tip->setCMassLocalPose(PxTransform(PxVec3(0,.125f,0),PxQuat(.5f,.5f,.5f,.5f)));
            if((frame && !step()) || !read(Read::eJOINT_TARGET_POSITION,1,"tp") ||
               !read(Read::eJOINT_TARGET_VELOCITY,1,"tv") || !read(Read::eJOINT_FORCE,1,"force") ||
               !read(Read::eJOINT_POSITION,1,"pos") || !read(Read::eLINK_INCOMING_JOINT_FORCE,12,"incoming") ||
               !read(Read::eROOT_GLOBAL_POSE,7,"root") || !read(Read::eLINK_GLOBAL_POSE,14,"links") ||
               !read(Read::eJOINT_VELOCITY,1,"jv") || !read(Read::eJOINT_ACCELERATION,1,"ja") ||
               !read(Read::eLINK_LINEAR_ACCELERATION,6,"la") || !read(Read::eLINK_LINEAR_VELOCITY,6,"lin") ||
               !read(Read::eLINK_ANGULAR_VELOCITY,6,"ang")) return false;
            continue;
        }
        if(!tendon && frame==1)
        {
            if(mode&4) w.tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,fixed);
            w.tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,!fixed);
        }
        if(!tendon && frame==2 && (mode&4))
        {
            Payload pos={{.125f}},vel={{1}},u={};
            if(!api.invoke(pos,Write::eJOINT_POSITION) || !api.invoke(vel,Write::eJOINT_VELOCITY) || !api.invoke(u,Op::eUPDATE_KINEMATIC)) return false;
        }
        if(!tendon && frame==4) w.tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,fixed);
        if(frame>=3 && !step()) return false;
        if(tendon && !transfer(api,trace,frame,spring,cable)) return false;
        if(!read(Read::eROOT_GLOBAL_POSE,7,"root") || !read(Read::eLINK_GLOBAL_POSE,14,"links") ||
           !read(Op::eMASS_MATRICES,49,"M") ||
           !read(Op::eGRAVITY_COMPENSATION,7,"g") ||
           !read(Op::eARTICULATION_COMS_WORLD_FRAME,3,"com") ||
           !read(Read::eJOINT_VELOCITY,1,"jv") || !read(Read::eJOINT_ACCELERATION,1,"ja") ||
           !read(Read::eLINK_LINEAR_ACCELERATION,6,"la") ||
           !read(Read::eLINK_LINEAR_VELOCITY,6,"lin") ||
           !read(Read::eLINK_ANGULAR_VELOCITY,6,"ang") ||
           !read(Op::eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION,7,"bias")) return false;
    }
    return true;
}
}
int main(int argc,char** argv)
{
#ifdef TEST_ARTICULATION_DRIVE_MOTION
    const PxU32 modes[]={32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47};
    return sceneTraceMain(argc,argv,"Articulation drives",modes,run);
#else
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19};
    return sceneTraceMain(argc,argv,"Articulation state",modes,run);
#endif
}
